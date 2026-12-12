#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Double-precision FFTW 3 ABI. Resolve the system runtime on import. */
typedef double fftw_complex[2];
typedef struct fftw_plan_s *fftw_plan;
#define FFTW_ESTIMATE (1u << 6)

static struct {
    void *(*malloc)(size_t);
    void (*free)(void *);
    fftw_plan (*plan_dft_r2c_1d)(int, double *, fftw_complex *, unsigned int);
    fftw_plan (*plan_dft_c2r_1d)(int, fftw_complex *, double *, unsigned int);
    void (*execute)(fftw_plan);
    void (*destroy_plan)(fftw_plan);
} fftw;

enum result {
    SOLVE_OK,
    ALLOCATION_FAILED,
    PLANNING_FAILED,
    INVALID_PREDICTION,
    RATIO_OVERFLOW,
    INVALID_UPDATE,
    INTERRUPTED
};

struct transform {
    int size;
    int padded_size;
    int frequency_size;
    double *time;
    fftw_complex *frequency;
    fftw_complex *kernel_frequency;
    fftw_plan forward;
    fftw_plan inverse;
};

/* Serialize PyRth's FFTW planning and cleanup, including across interpreters. */
static pthread_mutex_t planner_lock = PTHREAD_MUTEX_INITIALIZER;

static void apply_response(const struct transform *fft, const double *input,
                           int adjoint)
{
    memcpy(fft->time, input, (size_t) fft->size * sizeof(double));
    memset(fft->time + fft->size, 0,
           (size_t) (fft->padded_size - fft->size) * sizeof(double));
    fftw.execute(fft->forward);
    for (int i = 0; i < fft->frequency_size; ++i) {
        const double real = fft->frequency[i][0];
        const double imag = fft->frequency[i][1];
        const double kernel_real = fft->kernel_frequency[i][0];
        const double kernel_imag = adjoint ? -fft->kernel_frequency[i][1]
                                          : fft->kernel_frequency[i][1];

        fft->frequency[i][0] = real * kernel_real - imag * kernel_imag;
        fft->frequency[i][1] = real * kernel_imag + imag * kernel_real;
    }
    fftw.execute(fft->inverse);
}

static double direct_projection(const double *input, const double *row_weights,
                                int row, int size, int first_lag, int last_lag)
{
    const int first = row + first_lag > 0 ? row + first_lag : 0;
    const int last = row + last_lag < size - 1 ? row + last_lag : size - 1;
    const double *weights = row_weights + (size - 1 + first - row);
    double sum = 0.0;

    for (int column = first; column <= last; ++column) {
        sum += weights[column - first] * input[column];
    }
    return sum;
}

static enum result iterate(const struct transform *fft, const double *kernel,
                           const double *forward_rows, const double *observed,
                           double *estimate, double *ratio, int steps,
                           double roundoff_scale, int first_lag, int last_lag)
{
    const double inverse_normalization = 1.0 / fft->padded_size;
    double estimate_max = 0.0;
    for (int i = 0; i < fft->size; ++i) {
        if (estimate[i] > estimate_max) {
            estimate_max = estimate[i];
        }
    }

    for (int iteration = 0; iteration < steps; ++iteration) {
        double ratio_max = 0.0;
        double cutoff = roundoff_scale * estimate_max;
        apply_response(fft, estimate, 0);
        for (int i = 0; i < fft->size; ++i) {
            if (observed[i] == 0.0) {
                ratio[i] = 0.0;
                continue;
            }

            double prediction = fft->time[i] * inverse_normalization;
            if (!isfinite(prediction) || prediction <= cutoff) {
                prediction = direct_projection(estimate, forward_rows, i, fft->size,
                                               -last_lag, -first_lag);
            }
            if (!isfinite(prediction) || prediction <= 0.0) {
                return INVALID_PREDICTION;
            }

            ratio[i] = observed[i] / prediction;
            if (!isfinite(ratio[i])) {
                return RATIO_OVERFLOW;
            }
            if (ratio[i] > ratio_max) {
                ratio_max = ratio[i];
            }
        }

        estimate_max = 0.0;
        cutoff = roundoff_scale * ratio_max;
        apply_response(fft, ratio, 1);
        for (int i = 0; i < fft->size; ++i) {
            if (estimate[i] <= 0.0) {
                continue;
            }

            double correction = fft->time[i] * inverse_normalization;
            if (!isfinite(correction) || correction <= cutoff) {
                correction = direct_projection(ratio, kernel, i, fft->size,
                                               first_lag, last_lag);
            }
            const double updated = estimate[i] * correction;
            if (!isfinite(updated) || updated < 0.0) {
                return INVALID_UPDATE;
            }
            estimate[i] = updated;
            if (updated > estimate_max) {
                estimate_max = updated;
            }
        }
    }
    return SOLVE_OK;
}

static enum result solve_fftw(int size, int padded_size, long long steps,
                              const double *kernel, const double *forward_rows,
                              double roundoff_scale, int first_lag, int last_lag,
                              const double *observed, double *estimate)
{
    struct transform fft = {
        .size = size,
        .padded_size = padded_size,
        .frequency_size = padded_size / 2 + 1,
    };
    const size_t frequency_bytes = (size_t) fft.frequency_size * sizeof(fftw_complex);
    double *ratio = malloc((size_t) size * sizeof(double));
    enum result result = ALLOCATION_FAILED;
    pthread_mutex_lock(&planner_lock);
    fft.time = fftw.malloc((size_t) padded_size * sizeof(double));
    fft.frequency = fftw.malloc(frequency_bytes);
    fft.kernel_frequency = fftw.malloc(frequency_bytes);
    if (fft.time && fft.frequency && fft.kernel_frequency && ratio) {
        fft.forward = fftw.plan_dft_r2c_1d(padded_size, fft.time, fft.frequency,
                                           FFTW_ESTIMATE);
        fft.inverse = fftw.plan_dft_c2r_1d(padded_size, fft.frequency, fft.time,
                                           FFTW_ESTIMATE);
        result = PLANNING_FAILED;
    }
    pthread_mutex_unlock(&planner_lock);

    if (fft.forward && fft.inverse) {
        const int offset = size - 1;
        Py_BEGIN_ALLOW_THREADS
        memset(fft.time, 0, (size_t) padded_size * sizeof(double));
        memcpy(fft.time, kernel + offset, (size_t) size * sizeof(double));
        memcpy(fft.time + padded_size - offset, kernel, (size_t) offset * sizeof(double));
        fftw.execute(fft.forward);
        memcpy(fft.kernel_frequency, fft.frequency, frequency_bytes);
        Py_END_ALLOW_THREADS

        /* Periodically let Python handle signals during long update runs. */
        result = SOLVE_OK;
        while (steps > 0 && result == SOLVE_OK) {
            const int batch = steps > 1024 ? 1024 : (int) steps;
            Py_BEGIN_ALLOW_THREADS
            result = iterate(&fft, kernel, forward_rows, observed, estimate, ratio,
                             batch, roundoff_scale, first_lag, last_lag);
            Py_END_ALLOW_THREADS
            if (PyErr_CheckSignals() < 0) {
                result = INTERRUPTED;
            }
            steps -= batch;
        }
    }

    pthread_mutex_lock(&planner_lock);
    if (fft.forward) {
        fftw.destroy_plan(fft.forward);
    }
    if (fft.inverse) {
        fftw.destroy_plan(fft.inverse);
    }
    fftw.free(fft.kernel_frequency);
    fftw.free(fft.frequency);
    fftw.free(fft.time);
    pthread_mutex_unlock(&planner_lock);

    free(ratio);
    return result;
}

static int get_double_vector(PyObject *object, Py_buffer *view,
                             Py_ssize_t length, int writable)
{
    const int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | writable;
    if (PyObject_GetBuffer(object, view, flags) < 0) {
        return -1;
    }
    if (view->ndim != 1 || view->shape[0] != length || view->itemsize != (Py_ssize_t) sizeof(double)
        || strcmp(view->format, "d") != 0
        || (uintptr_t) view->buf % _Alignof(double) != 0) {
        PyErr_SetString(PyExc_ValueError, "Expected an aligned float64 vector of the requested length.");
        return -1;
    }
    return 0;
}

static PyObject *solve(PyObject *self, PyObject *args)
{
    (void) self;
    int size, padded_size, first_lag, last_lag;
    long long steps;
    double roundoff_scale;
    PyObject *kernel, *forward_rows, *observed, *estimate;
    if (!PyArg_ParseTuple(args, "iiLOOdiiOO:solve", &size, &padded_size,
                          &steps, &kernel, &forward_rows, &roundoff_scale,
                          &first_lag, &last_lag, &observed, &estimate)) {
        return NULL;
    }
    if (size < 1 || padded_size < 2LL * size - 1
        || (size_t) padded_size > PY_SSIZE_T_MAX / sizeof(double)
        || first_lag < 1 - size || first_lag > 0 || last_lag < 0 || last_lag >= size) {
        PyErr_SetString(PyExc_ValueError, "Invalid guarded FFTW grid dimensions.");
        return NULL;
    }

    Py_buffer kernel_view = {0}, forward_view = {0}, observed_view = {0}, estimate_view = {0};
    PyObject *result = NULL;
    if (get_double_vector(kernel, &kernel_view, 2 * (Py_ssize_t) size - 1, 0) < 0
        || get_double_vector(forward_rows, &forward_view, 2 * (Py_ssize_t) size - 1, 0) < 0
        || get_double_vector(observed, &observed_view, size, 0) < 0
        || get_double_vector(estimate, &estimate_view, size, PyBUF_WRITABLE) < 0) {
        goto release_views;
    }

    switch (solve_fftw(size, padded_size, steps, kernel_view.buf, forward_view.buf,
                      roundoff_scale, first_lag, last_lag, observed_view.buf,
                      estimate_view.buf)) {
    case SOLVE_OK:
        result = Py_NewRef(Py_True);
        break;
    case PLANNING_FAILED:
        result = Py_NewRef(Py_False);
        break;
    case ALLOCATION_FAILED:
        PyErr_NoMemory();
        break;
    case INVALID_PREDICTION:
        PyErr_SetString(PyExc_FloatingPointError,
                        "Bayesian deconvolution requires a finite positive prediction "
                        "for a positive observation.");
        break;
    case RATIO_OVERFLOW:
        PyErr_SetString(PyExc_FloatingPointError, "Bayesian deconvolution ratio overflowed.");
        break;
    case INVALID_UPDATE:
        PyErr_SetString(PyExc_FloatingPointError, "Bayesian deconvolution produced an invalid spectrum.");
        break;
    case INTERRUPTED:
        break;
    }

release_views:
    PyBuffer_Release(&estimate_view);
    PyBuffer_Release(&observed_view);
    PyBuffer_Release(&forward_view);
    PyBuffer_Release(&kernel_view);
    return result;
}

static PyMethodDef methods[] = {
    {"solve", solve, METH_VARARGS, "Run the guarded FFTW Bayesian iterations."},
    {NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    .m_name = "_bayesian_fftw",
    .m_size = -1,
    .m_methods = methods,
};

PyMODINIT_FUNC PyInit__bayesian_fftw(void)
{
    static void *handle;
    if (!handle) {
        void *library = dlopen("libfftw3.so.3", RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            PyErr_SetString(PyExc_ImportError, "The system FFTW 3 runtime is unavailable.");
            return NULL;
        }

        /* POSIX guarantees that dlsym can return function pointers. */
#define LOAD(member)                                                         \
        do {                                                                 \
            void *symbol = dlsym(library, "fftw_" #member);                   \
            if (!symbol) {                                                   \
                dlclose(library);                                            \
                PyErr_SetString(PyExc_ImportError, "FFTW 3 symbol is unavailable: fftw_" #member); \
                return NULL;                                                 \
            }                                                                \
            _Static_assert(sizeof(fftw.member) == sizeof(symbol), "FFTW pointer size"); \
            memcpy(&fftw.member, &symbol, sizeof(symbol));                    \
        } while (0)
        LOAD(malloc);
        LOAD(free);
        LOAD(plan_dft_r2c_1d);
        LOAD(plan_dft_c2r_1d);
        LOAD(execute);
        LOAD(destroy_plan);
#undef LOAD
        handle = library;
    }
    return PyModule_Create(&module);
}
