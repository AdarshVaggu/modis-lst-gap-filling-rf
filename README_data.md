# Data Sources & Download Instructions

## 1. MODIS MOD11A1 — Daily LST

- **Product:** MOD11A1 v061 (Terra, 1km daily LST)
- **Band:** LST_Day_1km → converted: value × 0.02 − 273.15 = °C
- **Period:** 2001-01-01 to 2025-12-31
- **Region:** Hyderabad, India (16.5–18.5°N, 77.5–80°E)
- **Grid:** 114 × 109 pixels @ 1 km, EPSG:32644

### Download via Google Earth Engine
```javascript
var region = ee.Geometry.Rectangle([77.5, 16.5, 80.0, 18.5]);

var lst = ee.ImageCollection('MODIS/061/MOD11A1')
  .filterDate('2001-01-01', '2025-12-31')
  .filterBounds(region)
  .select('LST_Day_1km')
  .map(function(img) {
    return img.multiply(0.02).subtract(273.15)
      .rename('LST_celsius')
      .copyProperties(img, ['system:time_start']);
  });

Export.image.toDrive({
  image: lst.toBands(),
  description: 'MOD11A1_LST_Hyderabad',
  folder: 'MODIS_LST',
  region: region,
  scale: 1000,
  crs: 'EPSG:32644',
  maxPixels: 1e13
});
```

### Download via NASA Earthdata
1. Visit: https://search.earthdata.nasa.gov/
2. Search: "MOD11A1"
3. Set spatial/temporal filters
4. Download HDF files and convert with rasterio

---

## 2. NDVI — MOD13Q1
```javascript
var ndvi = ee.ImageCollection('MODIS/061/MOD13Q1')
  .filterDate('2001-01-01','2025-12-31')
  .select('NDVI')
  .map(function(img){ return img.multiply(0.0001); });
```

## 3. DEM — SRTMGL1_003
```javascript
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation');
Export.image.toDrive({image:dem, scale:1000, region:region, crs:'EPSG:32644'});
```

---

## Artificial Gap Test Dataset (place files here)
```
data/
├── LST_gap_10.npy        # (1826, 114, 109) float32, NaN = gap
├── LST_gap_20.npy
├── LST_gap_30.npy
├── positions_10.npy      # list of {band:int, indices:array(N,2)}
├── positions_20.npy
├── positions_30.npy
├── true_values_10.npy    # ground truth at gap locations
├── true_values_20.npy
├── true_values_30.npy
├── removed_days_10.npy   # days with full temporal removal
├── removed_days_20.npy
└── removed_days_30.npy
```

**Loading:**
```python
import numpy as np
lst = np.load('data/LST_gap_10.npy')
pos = np.load('data/positions_10.npy', allow_pickle=True)
tv  = np.load('data/true_values_10.npy', allow_pickle=True)
# pos[0] -> {'band': 0, 'indices': array([[r,c], ...])}
```
