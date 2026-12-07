# Measured TTA inventory v2.0.0

The public fixture contains **28 measured traces, 14 device groups, two
source deposits, and 10,780 samples**. Both interface traces for a device
share a group. Three held time bands are sampled within each trace. Each
record is a published electrical thermal impedance in K/W.

| Property | Gong, Ga2O3 prototypes | Dong Hu, Delft TO247 IGBTs |
|---|---|---|
| Versioned deposit and rights | Figshare v1, CC BY 4.0. [Deposit](https://doi.org/10.6084/m9.figshare.31374319.v1) · [Rights and checksums](https://api.figshare.com/v2/articles/31374319/versions/1) | 4TU ResearchData v1, CC0 1.0. [Deposit](https://doi.org/10.4121/7275b39e-5fe4-4dee-81b7-093051d7d72a.v1) · [Version-level rights](https://api.datacite.org/dois/10.4121/7275b39e-5fe4-4dee-81b7-093051d7d72a.v1) |
| Devices, traces, and samples | Two prototype sub-modules, two interface conditions each, 151 samples per trace, 604 samples total | Twelve Infineon TRENCHSTOP IGBT7 dies in experimental Si TO247 packages, two interface conditions each, 424 samples per trace, 10,176 samples total |
| Original numerical record | `Main manuscript_Figure3_data.xlsx`, file 62040568, Figure 3a, columns A:B and C:D for B and F:G and H:I for C | `ch5.zip`, `ch5/Raw_data_Figure_5_12_Thermal_TST.zip`, zero thermal-shock cycle `<device>_0.txt` members, columns 1:2 and 3:4 |
| Excitation and temperature measurement | Controlled electrical TDIM power step, Analysis Tech Phase 12. The authors report the junction-to-cold-plate response normalized by applied power. [Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13219416/) | JEDEC 51-14 heat step-off after 40 A for 10 s, considered equilibrated by the author. Vce temperature calibration used 50 and 100 mA sense currents and about 2 mV/K sensitivity. [Thesis section 5.2.3](https://pure.tudelft.nl/ws/portalfiles/portal/210230891/dissertation_final_130624_DHu.pdf#page=136) |
| Interface conditions | Thermal grease and silicone oil for each sub-module | Two archived column pairs per device. The thesis and plotting script use different names for the first interface. The fixture retains the archived pair numbers. |
| Timestamp interval and sampling | 1 us to 100 s, log-like published timestamps. Original ADC clock and per-run power or junction coefficients are unavailable. | 120 us to 14.37976 s, irregular archived timestamps. The thesis reports a 400 us switch delay. Per-run watts and the exact clock origin of the export are unverified. |
| Fixture conversion | Reshape four time/Zth column pairs. Preserve published values and times. | Omit zero time and nonfinite padding, collapse identical repeated time/value pairs. Preserve the remaining times and values, with no time shift or filtering. |
| Samples per predicted band | 18 / 18 / 19 per trace | 52 / 57 / 56 per trace |

## All device groups and original records

The final impedance below is the last observed sample. It is not assumed to
be a steady-state resistance or an independently measured junction-to-case
resistance. `R4` has the opposite pair endpoint ordering from the other
Delft devices. The original columns and grouping are preserved.

| Source / device | Device construction | Paired records, in order | Last published Zth (K/W), in record order |
|---|---|---|---:|
| Gong / Ga2O3_B | Ga2O3, metal post | grease / oil | 2.56041 / 4.05297 |
| Gong / Ga2O3_C | Ga2O3, high-thermal-conductivity interface | grease / oil | 1.80924 / 3.23585 |
| Hu / F2 | Cu A / wire | pair1 / pair2 (`F2_0.txt`) | 1.72850 / 2.18915 |
| Hu / F4 | Cu A / wire | pair1 / pair2 (`F4_0.txt`) | 2.86021 / 3.48459 |
| Hu / G1 | Cu A / wire | pair1 / pair2 (`G1_0.txt`) | 1.15371 / 1.72075 |
| Hu / L4 | Cu A / ribbon | pair1 / pair2 (`L4_0.txt`) | 1.13444 / 1.70205 |
| Hu / M3 | Cu A / ribbon | pair1 / pair2 (`M3_0.txt`) | 1.71246 / 2.16417 |
| Hu / M4 | Cu A / ribbon | pair1 / pair2 (`M4_0.txt`) | 2.65912 / 3.17198 |
| Hu / O4 | Ag / wire | pair1 / pair2 (`O4_0.txt`) | 1.11607 / 1.72874 |
| Hu / R2 | Ag / wire | pair1 / pair2 (`R2_0.txt`) | 1.11196 / 1.79357 |
| Hu / R4 | Ag / wire | pair1 / pair2 (`R4_0.txt`) | 1.72076 / 1.18012 |
| Hu / S2 | Cu B / wire | pair1 / pair2 (`S2_0.txt`) | 1.16913 / 1.66922 |
| Hu / T2 | Cu B / wire | pair1 / pair2 (`T2_0.txt`) | 1.17500 / 1.61603 |
| Hu / U1 | Cu B / wire | pair1 / pair2 (`U1_0.txt`) | 1.19139 / 1.85269 |

The [manifest](manifest.json) identifies the fixture files and pins archive
and fixture hashes. The [offline gallery](README.md#run-from-the-repository-root)
includes the measured times and values for every trace in its numerical ZIP.

## Admission and attribution

Each admitted record documents a controlled heat step or equilibrated step-off,
junction thermometry, calibrated thermal impedance, observation times, and a
stable boundary condition. The acquisition identifiers keep repeated conditions
grouped by device. Each source version must explicitly permit redistribution.
Full attribution follows for the checked-in extracts.

- **Gong v1, Figure 3a.** Hehe Gong, Xin Yang, Boyan Wang, Zichen Zhang, Qingrui Yuchi, Zineng Yang, Matthew Porter, Hongchang Cui, Qin Yuan, Rong Zhang, Han Wang, Dong Dong, Jiandong Ye, Guo Quan Lu and Yuhao Zhang. *A megawatt ultra-wide bandgap semiconductor module for pulsed power electronics*, source dataset v1. The Figshare API for version 1 reports CC BY 4.0 and lists file 62040568, `Main manuscript_Figure3_data.xlsx`, MD5 `fe9b12021889bb5421ac9032787aee4d`. We inspected the workbook and reshaped the four measured time/Z column pairs in sheet Figure 3a. Each of two distinct sub-modules has two interface conditions (grease and silicone oil) with 151 published timestamps per trace. The paper describes electrical TDIM and gives K/W. The per-trace power and original ADC clock are unavailable. [Dataset v1](https://doi.org/10.6084/m9.figshare.31374319.v1) · [Version-level rights and files](https://api.figshare.com/v2/articles/31374319/versions/1) · [Methods](https://doi.org/10.1038/s41467-026-71274-6)

- **Dong Hu v1, Delft TO247.** Dong Hu, *Data underlying the PhD dissertation Low-temperature nanoparticles sintering technology in heterogeneous integration*. The 4TU v1 page and DataCite rights list specify CC0 1.0. The archived `ch5.zip` MD5 is `8d12e717cb8cd7349205fda23954682c`. Twelve individually labeled TO247 IGBTs contribute their two interface step-offs from Figure 5.12 at 0 thermal-shock cycles. The chapter's JEDEC TDIM method uses 40 A for 10 s before cutoff and voltage thermometry calibrated at about 2 mV/K. We preserve the numerical export's timestamps, remove time zero and nonfinite padding, and collapse only identical repeated measurements at the same timestamp. Naming of the first interface varies between the figure text and plotting code, so the manifest records column-pair labels. [Version and rights](https://data.4tu.nl/datasets/7275b39e-5fe4-4dee-81b7-093051d7d72a/1) · [DataCite rights metadata](https://api.datacite.org/dois/10.4121/7275b39e-5fe4-4dee-81b7-093051d7d72a.v1) · [Thesis, chapter 5](https://doi.org/10.4233/uuid:b8765c02-54c3-42c2-80d3-6098a9f6f934)
