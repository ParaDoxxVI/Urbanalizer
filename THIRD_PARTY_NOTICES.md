# Third-party notices

## Data included in this repository

| Files | Source | Licence |
|---|---|---|
| `Data/`, `OverpassResults/` | © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), extracted with Overpass Turbo and the Overpass API | [Open Database License (ODbL) 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| `GeoNames_cities.csv` | [GeoNames](https://www.geonames.org), file `cities5000` | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

Changes to the GeoNames data: city districts removed, reduced to six columns, plain ASCII names, two country names adjusted, sorted by population.

These licences cover the data only, not the program code.

## Services used while the program runs

- Map tiles, Nominatim geocoding and Overpass API: data © OpenStreetMap contributors, ODbL
- Wikidata: structured data under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)

## Python packages

They are installed separately and not included here.

| Package | Licence |
|---|---|
| [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) by Tom Schimansky | MIT (since 5.1, CC0 1.0 before) |
| [TkinterMapView](https://github.com/TomSchimansky/TkinterMapView) by Tom Schimansky | CC0 1.0 |
| OSMnx, geopy, overpy | MIT |
| GeoPandas, Shapely, NumPy, scikit-learn | BSD 3-Clause (NumPy includes parts under other permissive licences) |
| Matplotlib | Matplotlib licence (PSF based) |
| qwikidata | Apache 2.0 |
