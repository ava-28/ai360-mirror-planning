# Data

| Folder | Contents | Git |
|---|---|---|
| `raw/` | Generator outputs as rendered | ignored |
| `processed/` | Resized or converted data for training | ignored |
| `rgb/` | RGB images | ignored |
| `masks/` | Ground-truth mirror masks | ignored |
| `metadata/` | Scene parameters, generator configuration, seeds, camera pose | tracked |
| `splits/` | Train, validation, and test split definitions (by scene seed) | tracked |

Data is regenerated from the generator configuration and seeds recorded in `metadata/`. Record the location and size of any dataset kept elsewhere (for example on Colab or Google Drive) here.

## Dataset record

- Generator version (commit):
- Number of scenes per split:
- Image resolution:
- Location:
