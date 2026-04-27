import io
import base64
import folium
import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform_bounds
import matplotlib.cm as cm
import matplotlib.colors as mcolors

def generate_interactive_map(classified_arr, transform, crs, cmap_custom):
    """
    Creates a Folium interactive map with the classified numpy array overlayed.
    """
    height, width = classified_arr.shape
    
    # 1. Map classified classes to RGBA colors
    rgba_img = np.zeros((height, width, 4), dtype=np.uint8)
    for cls_val, hex_color in cmap_custom.items():
        if cls_val == 0:
            continue # Transparent
        hex_color = hex_color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        mask = (classified_arr == cls_val)
        rgba_img[mask, 0] = r
        rgba_img[mask, 1] = g
        rgba_img[mask, 2] = b
        rgba_img[mask, 3] = 178 # ~70% opacity (0-255)

    # 2. Convert to PNG in memory and Base64 Encode
    img = Image.fromarray(rgba_img, 'RGBA')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    encoded_img = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
    data_url = f"data:image/png;base64,{encoded_img}"
    
    # 3. Calculate bounding box in Lat/Lon (EPSG:4326)
    left, bottom, right, top = rasterio.transform.array_bounds(height, width, transform)
    lon_min, lat_min, lon_max, lat_max = transform_bounds(
        crs, 'EPSG:4326', left, bottom, right, top
    )
    
    bounds = [[lat_min, lon_min], [lat_max, lon_max]]
    
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    
    # 4. Create Folium Map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles='CartoDB positron')
    
    # Add satellite basemap option
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Esri Satellite',
        overlay=False,
        control=True
    ).add_to(m)
    
    # Add the classification overlay
    folium.raster_layers.ImageOverlay(
        image=data_url,
        bounds=bounds,
        opacity=0.9,
        name='Classified Land Cover',
        interactive=True,
        cross_origin=False,
    ).add_to(m)
    
    folium.LayerControl().add_to(m)
    
    return m

def generate_continuous_map(arr, transform, crs, cmap_name='RdYlGn', vmin=-0.5, vmax=0.5, opacity=0.8, name='Difference Map'):
    """
    Creates a Folium interactive map with a continuous numpy array overlayed.
    """
    height, width = arr.shape
    
    # 1. Map continuous values to RGBA colors
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    colormap = cm.get_cmap(cmap_name)
    rgba_img = colormap(norm(arr), bytes=True)
    
    # Mask out NaNs
    nan_mask = np.isnan(arr)
    rgba_img[nan_mask, 3] = 0
    
    # 2. Convert to PNG in memory and Base64 Encode
    img = Image.fromarray(rgba_img, 'RGBA')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='PNG')
    encoded_img = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')
    data_url = f"data:image/png;base64,{encoded_img}"
    
    # 3. Calculate bounding box in Lat/Lon (EPSG:4326)
    left, bottom, right, top = rasterio.transform.array_bounds(height, width, transform)
    lon_min, lat_min, lon_max, lat_max = transform_bounds(
        crs, 'EPSG:4326', left, bottom, right, top
    )
    
    bounds = [[lat_min, lon_min], [lat_max, lon_max]]
    center_lat = (lat_min + lat_max) / 2
    center_lon = (lon_min + lon_max) / 2
    
    # 4. Create Folium Map
    m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles='CartoDB positron')
    
    folium.TileLayer(
        tiles='https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
        attr='Esri',
        name='Esri Satellite',
        overlay=False,
        control=True
    ).add_to(m)
    
    folium.raster_layers.ImageOverlay(
        image=data_url,
        bounds=bounds,
        opacity=opacity,
        name=name,
        interactive=True,
        cross_origin=False,
    ).add_to(m)
    
    folium.LayerControl().add_to(m)
    
    return m
