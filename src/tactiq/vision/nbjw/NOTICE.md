# Third-party code: No Bells, Just Whistles

Source: https://github.com/mguti97/No-Bells-Just-Whistles (commit bd993b3, October 2024)
Paper: M. Gutiérrez-Pérez and A. Agudo, "No Bells, Just Whistles: Sports Field Registration by
Leveraging Geometric Properties", CVPR Workshops 2024.
Licence: GNU General Public License v2.0 (the `LICENSE` file in this folder).

Copied unchanged: `cls_hrnet.py`, `cls_hrnet_l.py` (from `model/`), `utils_calib.py`,
`hrnetv2_w48.yaml`, `hrnetv2_w48_l.yaml` (from `config/`). Copied from `utils/` and changed:
`utils_heatmap.py`, whose two square max-pools are done as two 1-D passes (same result, faster on a CPU).

Weights, downloaded at build time from the v1.0.0 release, not committed:

| file | sha256 |
|---|---|
| SV_kp | 7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113 |
| SV_lines | 2751242917f8c0f858a396e0cfe4521be39fe07bf049590eb21714526acecac1 |
