# URBANALIZER
An app to evaluate cities around the world and visualize information. The app is in its development phase and requires a lot of improvements.

## Usage
There are two main files: `main_with_txt.py` and `main_manual_with_geojson.py`.
They are essentially the same app, except that they differ in their file reading type.

- `main_with_txt.py` has a built-in function to extract city data via the "Overpass Turbo" tab.
- For `main_manual_with_geojson.py`, one must extract the city data in the browser with Overpass Turbo, rename the downloaded geojson file and put it in the directory `Data`.

This application was created for a school project in the subjects geography and computer science.

## Attribution
- Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), available under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/1-0/). Queried through Nominatim, Overpass API and Overpass Turbo.
- City list based on [GeoNames](https://www.geonames.org), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), modified.
- User interface built with [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) and [TkinterMapView](https://github.com/TomSchimansky/TkinterMapView) by Tom Schimansky.

Full list: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
