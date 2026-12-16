# Benchmark corpus data sources

All assets in the benchmark corpus are CC0 1.0 Universal (public domain dedication):

- **Poly Haven** — https://polyhaven.com — CC0. Credit: Poly Haven (polyhaven.com) and the individual authors listed below.
- **ambientCG** — https://ambientcg.com — CC0. Assets are credited to ambientCG; the public API does not expose a per-asset author field.

The pinned manifest with every map URL, checksum and byte size is
`tools/corpus-manifest.tsv`; `tools/fetch-bench-data.sh` downloads, verifies and unpacks
the assets into the gitignored `data/corpus` directory. Maps used: Poly Haven
`Diffuse`, `nor_gl`, `arm` (R=AO, G=roughness, B=metalness) and `Displacement`; ambientCG
the `JPG` archive's Color, NormalGL, Roughness, AmbientOcclusion, Displacement and
Metalness maps where present. Missing maps use the neutral defaults in
`latent_texture::material::CHANNEL_DEFAULTS`.

## Poly Haven

| asset | id | category | res | authors | license | page | maps |
|---|---|---|---|---|---|---|---|
| Brick Wall 001 | `brick_wall_001` | brick | 4k | Dimitrios Savva, Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/brick_wall_001 | Diffuse, nor_gl, arm, Displacement |
| Brick Wall 09 | `brick_wall_09` | brick | 2k | Matterfield, Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/brick_wall_09 | Diffuse, nor_gl, arm, Displacement |
| Brushed Concrete | `brushed_concrete` | concrete | 2k | Dario Barresi, Dimitrios Savva | CC0 1.0 | https://polyhaven.com/a/brushed_concrete | Diffuse, nor_gl, arm, Displacement |
| Concrete Floor 02 | `concrete_floor_02` | concrete | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/concrete_floor_02 | Diffuse, nor_gl, arm, Displacement |
| Brown Planks 03 | `brown_planks_03` | wood | 4k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/brown_planks_03 | Diffuse, nor_gl, arm, Displacement |
| American Walnut Veneer | `american_walnut_veneer` | wood | 2k | Jenelle van Heerden | CC0 1.0 | https://polyhaven.com/a/american_walnut_veneer | Diffuse, nor_gl, arm, Displacement |
| Blue Metal Plate | `blue_metal_plate` | metal | 4k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/blue_metal_plate | Diffuse, nor_gl, arm, Displacement |
| Metal Plate 02 | `metal_plate_02` | metal | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/metal_plate_02 | Diffuse, nor_gl, arm, Displacement |
| Brown Leather | `brown_leather` | fabric | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/brown_leather | Diffuse, nor_gl, arm, Displacement |
| Denim Fabric | `denim_fabric` | fabric | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/denim_fabric | Diffuse, nor_gl, arm, Displacement |
| Rock Wall 08 | `rock_wall_08` | rock | 2k | Amal Kumar | CC0 1.0 | https://polyhaven.com/a/rock_wall_08 | Diffuse, nor_gl, arm, Displacement |
| Aerial Rocks 02 | `aerial_rocks_02` | rock | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/aerial_rocks_02 | Diffuse, nor_gl, arm, Displacement |
| Asphalt 01 | `asphalt_01` | ground | 2k | Charlotte Baglioni, Dario Barresi | CC0 1.0 | https://polyhaven.com/a/asphalt_01 | Diffuse, nor_gl, arm, Displacement |
| Brown Floor Tilles | `brown_floor_tiles` | tile | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/brown_floor_tiles | Diffuse, nor_gl, arm, Displacement |
| Grey Plaster | `grey_plaster` | plaster | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/grey_plaster | Diffuse, nor_gl, arm, Displacement |
| Leafy Grass | `leafy_grass` | organic | 2k | Charlotte Baglioni | CC0 1.0 | https://polyhaven.com/a/leafy_grass | Diffuse, nor_gl, arm, Displacement |
| Green Metal Rust | `green_metal_rust` | rust | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/green_metal_rust | Diffuse, nor_gl, arm, Displacement |
| Blue Painted Planks | `blue_painted_planks` | painted | 2k | Rob Tuytel | CC0 1.0 | https://polyhaven.com/a/blue_painted_planks | Diffuse, nor_gl, arm, Displacement |

## ambientCG

| asset | id | category | res | author | license | page | archive |
|---|---|---|---|---|---|---|---|
| Bricks 097 | `Bricks097` | brick | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Bricks097 | Bricks097_2K-JPG.zip |
| Concrete 034 | `Concrete034` | concrete | 4k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Concrete034 | Concrete034_4K-JPG.zip |
| Concrete 047 A | `Concrete047A` | concrete | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Concrete047A | Concrete047A_2K-JPG.zip |
| Wood 051 | `Wood051` | wood | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Wood051 | Wood051_2K-JPG.zip |
| Wood Floor 064 | `WoodFloor064` | wood | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=WoodFloor064 | WoodFloor064_2K-JPG.zip |
| Metal 032 | `Metal032` | metal | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Metal032 | Metal032_2K-JPG.zip |
| Metal 063 | `Metal063` | rust | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Metal063 | Metal063_2K-JPG.zip |
| Fabric 085 | `Fabric085` | fabric | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Fabric085 | Fabric085_2K-JPG.zip |
| Carpet 016 | `Carpet016` | fabric | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Carpet016 | Carpet016_2K-JPG.zip |
| Rock 058 | `Rock058` | rock | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Rock058 | Rock058_2K-JPG.zip |
| Rock 064 | `Rock064` | rock | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Rock064 | Rock064_2K-JPG.zip |
| Asphalt 033 | `Asphalt033` | ground | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Asphalt033 | Asphalt033_2K-JPG.zip |
| Road 012 A | `Road012A` | ground | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Road012A | Road012A_2K-JPG.zip |
| Tiles 141 | `Tiles141` | tile | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Tiles141 | Tiles141_2K-JPG.zip |
| Plaster 001 | `Plaster001` | plaster | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Plaster001 | Plaster001_2K-JPG.zip |
| Grass 001 | `Grass001` | organic | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Grass001 | Grass001_2K-JPG.zip |
| Painted Plaster 017 | `PaintedPlaster017` | painted | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=PaintedPlaster017 | PaintedPlaster017_2K-JPG.zip |
| Ground 037 | `Ground037` | organic | 2k | ambientCG | CC0 1.0 | https://ambientcg.com/view?id=Ground037 | Ground037_2K-JPG.zip |
