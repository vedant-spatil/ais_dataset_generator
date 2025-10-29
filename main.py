import random
import csv
import json
from datetime import datetime, timedelta
from typing import Dict, Tuple, List, Optional
import math
import pandas as pd
from shapely.geometry import Point, Polygon
from shapely.strtree import STRtree
import logging
from functools import lru_cache
import time
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='shapely')

def setup_logging(log_level=logging.INFO):
    log_formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(funcName)-15s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_formatter)
    console_handler.setLevel(log_level)
    
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.addHandler(console_handler)
    
    return logger

logger = setup_logging()

def track_performance(func):
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        if execution_time > 1.0:
            logger.info(f"{func.__name__} took {execution_time:.2f}s")
        return result
    return wrapper

@track_performance
def load_traffic_zones(filename: str = 'data/rules.json') -> List[Dict]:
    logger.info(f"Loading traffic zones from {filename}")
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        zones = []
        for rule in data.get('rules', []):
            zone_data = {
                'name': rule['zone'],
                'polygon': Polygon(rule['polygon']),
                'ship_types': rule['ship_types']
            }
            zones.append(zone_data)
        
        logger.info(f"Loaded {len(zones)} high traffic zones")
        return zones
    
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
        return []

@track_performance
def load_vessel_data_from_json(filename: str = 'data/ground_truth.json') -> List[Dict]:
    logger.info(f"Loading minimal vessel data from {filename}")
    vessel_data = []
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        logger.info(f"Loaded {len(raw_data)} records from ground_truth.json")
        
        mmsi_seen = set()
        for record in raw_data:
            MMSI = str(record.get('MMSI', '')).strip()
            VesselName = str(record.get('NAME', '')).strip()
            IMO = str(record.get('IMO', '')).strip()
            CallSign = str(record.get('CALLSIGN', '')).strip()
            Draft = str(record.get('DRAUGHT', '0')).strip()
            
            if not MMSI or MMSI == '0' or MMSI in mmsi_seen:
                continue
            
            if not VesselName or not CallSign:
                continue
                
            mmsi_seen.add(MMSI)
            
            vessel = {
                'MMSI': MMSI,
                'VesselName': VesselName,
                'IMO': IMO if IMO and IMO != '0' else '0',
                'CallSign': CallSign,
                'Draft': Draft if Draft and Draft != '0' else '5.0'
            }
            
            vessel_data.append(vessel)
        
        logger.info(f"Processed {len(vessel_data)} vessels with valid MMSI, name, and callsign")
        logger.info(f"Sample vessel: MMSI={vessel_data[0]['MMSI']}, Name='{vessel_data[0]['VesselName']}', Callsign='{vessel_data[0]['CallSign']}'")
        return vessel_data
        
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
        return []

@track_performance
@lru_cache(maxsize=1)
def load_ports_from_json(filename: str = 'data/ports.json') -> List[Dict]:
    logger.info(f"Loading ports from {filename}")
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            ports_data = json.load(f)
        logger.info(f"Loaded {len(ports_data)} ports")
        return ports_data
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
        return []

@track_performance
@lru_cache(maxsize=1)
def load_mmsi_codes(filename: str = 'data/mmsi_codes.csv') -> Dict[str, str]:
    logger.info(f"Loading MMSI codes from {filename}")
    try:
        df = pd.read_csv(filename, dtype=str)
        mmsi_codes = dict(zip(df['Digit'], df['Allocated to']))
        logger.info(f"Loaded {len(mmsi_codes)} MMSI codes")
        return mmsi_codes
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
        return {}

@track_performance
@lru_cache(maxsize=1)
def load_callsign_codes(filename: str = 'data/callsign_codes.csv') -> Dict[str, str]:
    logger.info(f"Loading callsign codes from {filename}")
    try:
        df = pd.read_csv(filename, dtype=str)
        callsign_codes = dict(zip(df['Callsign'], df['Allocated_to']))
        logger.info(f"Loaded {len(callsign_codes)} callsign codes")
        return callsign_codes
    except Exception as e:
        logger.error(f"Error loading {filename}: {e}")
        return {}

@track_performance
def load_world_map(filename: str = 'data/worldmap_json.json') -> Tuple[List[Polygon], Optional[STRtree]]:
    logger.info(f"Loading and processing world map from {filename}")
    land_polygons = []
    
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            geojson_data = json.load(f)
        
        logger.info(f"Processing {len(geojson_data.get('features', []))} map features")
        processed_features = 0
        multipolygon_count = 0
        polygon_count = 0
        
        for feature in geojson_data.get('features', []):
            geometry = feature.get('geometry', {})
            geometry_type = geometry.get('type')
            
            if geometry_type == 'MultiPolygon':
                multipolygon_count += 1
                for polygon_group in geometry.get('coordinates', []):
                    if polygon_group and len(polygon_group) > 0:
                        try:
                            outer_ring = polygon_group[0]
                            holes = polygon_group[1:] if len(polygon_group) > 1 else None
                            
                            if len(outer_ring) >= 4:
                                if holes:
                                    polygon = Polygon(outer_ring, holes)
                                else:
                                    polygon = Polygon(outer_ring)
                                
                                if polygon.is_valid and not polygon.is_empty and polygon.area > 1e-10:
                                    land_polygons.append(polygon)
                        except Exception as e:
                            logger.debug(f"Error processing MultiPolygon component: {e}")
                            continue
                            
            elif geometry_type == 'Polygon':
                polygon_count += 1
                polygon_coords = geometry.get('coordinates', [])
                if polygon_coords and len(polygon_coords) > 0:
                    try:
                        outer_ring = polygon_coords[0]
                        holes = polygon_coords[1:] if len(polygon_coords) > 1 else None
                        
                        if len(outer_ring) >= 4:
                            if holes:
                                polygon = Polygon(outer_ring, holes)
                            else:
                                polygon = Polygon(outer_ring)
                            
                            if polygon.is_valid and not polygon.is_empty and polygon.area > 1e-10:
                                land_polygons.append(polygon)
                    except Exception as e:
                        logger.debug(f"Error processing Polygon: {e}")
                        continue
            
            processed_features += 1
            if processed_features % 50 == 0:
                logger.info(f"Processed {processed_features} features ({multipolygon_count} MultiPolygons, {polygon_count} Polygons), found {len(land_polygons)} valid land polygons")
        
        logger.info(f"Successfully loaded {len(land_polygons)} land polygons from {multipolygon_count} MultiPolygons and {polygon_count} Polygons")
        
        if land_polygons:
            logger.info("Building spatial index for efficient land detection...")
            spatial_index = STRtree(land_polygons)
            logger.info("Spatial index built successfully - land filtering ready!")
            return land_polygons, spatial_index
        else:
            logger.warning("No valid land polygons found!")
            return [], None
            
    except Exception as e:
        logger.error(f"Error loading world map {filename}: {e}")
        return [], None

logger.info("Initializing global data...")
start_time = time.time()

VESSEL_DATABASE = load_vessel_data_from_json()  
PORTS_DATABASE = load_ports_from_json()
MMSI_CODES = load_mmsi_codes()
CALLSIGN_CODES = load_callsign_codes()
TRAFFIC_ZONES = load_traffic_zones()  
LAND_POLYGONS, SPATIAL_INDEX = load_world_map()

init_time = time.time() - start_time
logger.info(f"Global data initialization completed in {init_time:.2f}s")

@lru_cache(maxsize=10000)
def is_point_on_land(lat: float, lon: float) -> bool:
    if not SPATIAL_INDEX or not LAND_POLYGONS:
        logger.warning("No land polygon data available - using fallback detection")
        return is_point_on_major_landmass(lat, lon)
    
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        logger.debug(f"Invalid coordinates: lat={lat}, lon={lon}")
        return True
    
    point = Point(lon, lat)
    
    try:
        possible_indices = list(SPATIAL_INDEX.query(point))
        
        if not possible_indices:
            return False
            
        for poly_index in possible_indices:
            try:
                polygon = LAND_POLYGONS[poly_index]
                if polygon.contains(point) or polygon.intersects(point.buffer(0.001)):
                    return True
            except Exception as e:
                logger.debug(f"Error checking polygon {poly_index} containment: {e}")
                try:
                    polygon = LAND_POLYGONS[poly_index]
                    bounds = polygon.bounds
                    if bounds[0] <= lon <= bounds[2] and bounds[1] <= lat <= bounds[3]:
                        return True
                except:
                    continue
                
        return False
        
    except Exception as e:
        logger.error(f"Error in land detection for ({lat}, {lon}): {e}")
        return is_point_on_major_landmass(lat, lon)

def is_point_on_major_landmass(lat: float, lon: float) -> bool:
    major_landmasses = [
        {"lat": (25, 75), "lon": (-170, -50)},
        {"lat": (-60, 15), "lon": (-85, -30)},
        {"lat": (35, 72), "lon": (-10, 40)},
        {"lat": (10, 75), "lon": (40, 180)},
        {"lat": (-35, 40), "lon": (-20, 55)},
        {"lat": (-45, -10), "lon": (110, 155)},
        {"lat": (-90, -60), "lon": (-180, 180)},
        {"lat": (60, 85), "lon": (-75, -10)},
    ]
    
    for landmass in major_landmasses:
        lat_min, lat_max = landmass["lat"]
        lon_min, lon_max = landmass["lon"]
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return True
    
    return False

def is_near_port(vessel_lat: float, vessel_lon: float, port_lat: float, port_lon: float, threshold_nm: float = 2.0) -> bool:
    distance = calculate_distance(vessel_lat, vessel_lon, port_lat, port_lon)
    return distance <= threshold_nm

@track_performance
def generate_positions_by_traffic_zones(count: int) -> List[Tuple[float, float, str, float]]:
    logger.info(f"Generating {count} positions distributed by traffic zones")
    
    positions = []
    high_traffic_count = int(count * 0.5)
    open_sea_normal_count = int(count * 0.4) 
    open_sea_slow_count = count - high_traffic_count - open_sea_normal_count
    
    logger.info(f"Distribution: {high_traffic_count} high-traffic, {open_sea_normal_count} open-sea normal, {open_sea_slow_count} open-sea slow")
    
    for _ in range(high_traffic_count):
        max_attempts = 100
        for attempt in range(max_attempts):
            if TRAFFIC_ZONES:
                zone = random.choice(TRAFFIC_ZONES)
                bounds = zone['polygon'].bounds
                
                lat = random.uniform(bounds[1], bounds[3])
                lon = random.uniform(bounds[0], bounds[2])
                
                if zone['polygon'].contains(Point(lon, lat)) and not is_point_on_land(lat, lon):
                    positions.append((lat, lon, "high_traffic", 3.0))
                    break
        else:
            lat, lon = generate_open_sea_position()
            positions.append((lat, lon, "high_traffic", 3.0))
    
    for _ in range(open_sea_normal_count):
        lat, lon = generate_open_sea_position()
        positions.append((lat, lon, "open_sea_normal", 7.0))
    
    for _ in range(open_sea_slow_count):
        lat, lon = generate_open_sea_position()
        positions.append((lat, lon, "open_sea_slow", 3.0))
    
    logger.info(f"Generated {len(positions)} positions by traffic zones")
    return positions

def generate_open_sea_position() -> Tuple[float, float]:
    ocean_regions = [
        {"lat_range": (30, 65), "lon_range": (-70, -10), "weight": 0.25},
        {"lat_range": (-40, 10), "lon_range": (-50, 15), "weight": 0.12},
        {"lat_range": (20, 55), "lon_range": (130, -120), "weight": 0.22},
        {"lat_range": (-40, 0), "lon_range": (150, -70), "weight": 0.13},
        {"lat_range": (-35, 25), "lon_range": (40, 120), "weight": 0.18},
        {"lat_range": (30, 46), "lon_range": (-6, 36), "weight": 0.05},
        {"lat_range": (10, 30), "lon_range": (50, 75), "weight": 0.05},
    ]
    
    max_attempts = 100
    for _ in range(max_attempts):
        region = random.choices(ocean_regions, weights=[r["weight"] for r in ocean_regions])[0]
        lat_min, lat_max = region["lat_range"]
        lon_min, lon_max = region["lon_range"]
        
        lat = round(random.uniform(lat_min, lat_max), 6)
        
        if lon_max < lon_min:
            if random.random() < 0.5:
                lon = round(random.uniform(lon_min, 180), 6)
            else:
                lon = round(random.uniform(-180, lon_max), 6)
        else:
            lon = round(random.uniform(lon_min, lon_max), 6)
        
        if not is_point_on_land(lat, lon) and not is_in_high_traffic_zone(lat, lon, TRAFFIC_ZONES):
            return lat, lon
    
    return 35.0, -40.0

def generate_valid_ocean_positions(count: int) -> List[Tuple[float, float]]:
    logger.info(f"Generating {count} valid ocean positions using WorldMap MultiPolygon data")
    
    positions = []
    max_attempts = count * 30 
    
    ocean_regions = [
        {"lat_range": (30, 65), "lon_range": (-70, -10), "weight": 0.25, "name": "North Atlantic"},
        {"lat_range": (-40, 10), "lon_range": (-50, 15), "weight": 0.12, "name": "South Atlantic"},
        {"lat_range": (20, 55), "lon_range": (130, -120), "weight": 0.22, "name": "North Pacific"}, 
        {"lat_range": (-40, 0), "lon_range": (150, -70), "weight": 0.13, "name": "South Pacific"},
        {"lat_range": (-35, 25), "lon_range": (40, 120), "weight": 0.18, "name": "Indian Ocean"},
        {"lat_range": (30, 46), "lon_range": (-6, 36), "weight": 0.05, "name": "Mediterranean"},
        {"lat_range": (10, 30), "lon_range": (50, 75), "weight": 0.05, "name": "Arabian Sea"},
    ]
    
    attempt = 0
    rejected_land = 0
    region_stats = {region["name"]: 0 for region in ocean_regions}
    
    while len(positions) < count and attempt < max_attempts:
        region = random.choices(ocean_regions, weights=[r["weight"] for r in ocean_regions])[0]
        
        lat_min, lat_max = region["lat_range"]
        lon_min, lon_max = region["lon_range"]
        
        lat = round(random.uniform(lat_min, lat_max), 6)
        
        if lon_max < lon_min:
            if random.random() < 0.5:
                lon = round(random.uniform(lon_min, 180), 6)
            else:
                lon = round(random.uniform(-180, lon_max), 6)
        else:
            lon = round(random.uniform(lon_min, lon_max), 6)
        
        if not is_point_on_land(lat, lon):
            positions.append((lat, lon))
            region_stats[region["name"]] += 1
        else:
            rejected_land += 1
        
        attempt += 1
        
        if attempt % 1000 == 0:
            success_rate = (len(positions) / attempt) * 100
            logger.info(f"Ocean generation progress: {len(positions)}/{count} found, {success_rate:.1f}% success rate")
    
    if len(positions) < count:
        logger.warning(f"Only generated {len(positions)}/{count} ocean positions after {attempt} attempts")
    else:
        logger.info(f"Successfully generated {len(positions)} ocean positions")
    
    logger.info(f"Rejected {rejected_land} land positions using MultiPolygon filtering")
    
    for region_name, region_count in region_stats.items():
        if region_count > 0:
            percentage = (region_count / len(positions)) * 100
            logger.info(f"  {region_name}: {region_count} positions ({percentage:.1f}%)")
    
    return positions

def validate_land_detection_system():
    logger.info("Validating land detection system...")
    
    test_lat, test_lon = 40.7128, -74.0060
    logger.info(f"Testing NYC coordinates: ({test_lat}, {test_lon})")
    
    if SPATIAL_INDEX and LAND_POLYGONS:
        point = Point(test_lon, test_lat)
        possible_indices = list(SPATIAL_INDEX.query(point))
        logger.info(f"Spatial index found {len(possible_indices)} possible polygons near NYC")
        
        if possible_indices:
            for i, poly_index in enumerate(possible_indices[:3]):
                try:
                    polygon = LAND_POLYGONS[poly_index]
                    contains = polygon.contains(point)
                    intersects = polygon.intersects(point.buffer(0.001))
                    bounds = polygon.bounds
                    logger.info(f"  Polygon {i} (index {poly_index}): contains={contains}, intersects={intersects}, bounds={bounds}")
                except Exception as e:
                    logger.error(f"  Polygon {i} (index {poly_index}) error: {e}")
    
    known_land_points = [
        (40.7128, -74.0060, "New York City, USA"),
        (51.5074, -0.1278, "London, UK"),
        (35.6762, 139.6503, "Tokyo, Japan"),
        (-33.8688, 151.2093, "Sydney, Australia"),
        (55.7558, 37.6173, "Moscow, Russia"),
        (41.9028, 12.4964, "Rome, Italy"),
        (-22.9068, -43.1729, "Rio de Janeiro, Brazil"),
        (30.0444, 31.2357, "Cairo, Egypt"),
    ]
    
    known_ocean_points = [
        (45.0, -40.0, "North Atlantic shipping lane"),
        (-20.0, -30.0, "South Atlantic ocean"),
        (35.0, 150.0, "North Pacific shipping lane"),
        (-15.0, 70.0, "Indian Ocean"),
        (37.0, 15.0, "Mediterranean Sea"),
        (25.0, 55.0, "Arabian Sea"),
    ]
    
    land_correct = 0
    land_total = len(known_land_points)
    
    logger.info("Testing known land points:")
    for lat, lon, name in known_land_points:
        is_land = is_point_on_land(lat, lon)
        status = "CORRECT" if is_land else "INCORRECT"
        logger.info(f"  {name}: {status} (detected as {'land' if is_land else 'ocean'})")
        if is_land:
            land_correct += 1
    
    ocean_correct = 0
    ocean_total = len(known_ocean_points)
    
    logger.info("Testing known ocean points:")
    for lat, lon, name in known_ocean_points:
        is_land = is_point_on_land(lat, lon)
        is_ocean = not is_land
        status = "CORRECT" if is_ocean else "INCORRECT"
        logger.info(f"  {name}: {status} (detected as {'ocean' if is_ocean else 'land'})")
        if is_ocean:
            ocean_correct += 1
    
    land_accuracy = (land_correct / land_total) * 100
    ocean_accuracy = (ocean_correct / ocean_total) * 100
    overall_accuracy = ((land_correct + ocean_correct) / (land_total + ocean_total)) * 100
    
    logger.info(f"Land detection accuracy: {land_correct}/{land_total} ({land_accuracy:.1f}%)")
    logger.info(f"Ocean detection accuracy: {ocean_correct}/{ocean_total} ({ocean_accuracy:.1f}%)")
    logger.info(f"Overall accuracy: {land_correct + ocean_correct}/{land_total + ocean_total} ({overall_accuracy:.1f}%)")
    
    return overall_accuracy >= 80

if LAND_POLYGONS and SPATIAL_INDEX:
    logger.info("Running land detection validation...")
    validation_success = validate_land_detection_system()
    if validation_success:
        logger.info("Land detection system validated successfully!")
    else:
        logger.warning("Land detection system validation failed - check WorldMap JSON data")
else:
    logger.warning("No MultiPolygon data loaded - land filtering will use fallback method")

@lru_cache(maxsize=5000)
def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 3440.065
    
    lat1_rad = math.radians(lat1)
    lat2_rad = math.radians(lat2)
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    a = (math.sin(delta_lat / 2) ** 2 + 
         math.cos(lat1_rad) * math.cos(lat2_rad) * 
         math.sin(delta_lon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    
    return R * c

def is_in_high_traffic_zone(lat: float, lon: float, traffic_zones: List[Dict]) -> bool:
    point = Point(lon, lat)
    for zone in traffic_zones:
        if zone['polygon'].contains(point):
            return True
    return False

SHIP_TYPES = {
    20: {"name": "Wing in ground", "length": (50, 200), "beam": (8, 32), "draught": (3, 12), "sog_range": (15, 25)},
    30: {"name": "Fishing", "length": (15, 120), "beam": (4, 18), "draught": (2, 8), "sog_range": (2, 10)},
    31: {"name": "Towing", "length": (20, 100), "beam": (6, 15), "draught": (2, 6), "sog_range": (0, 12)},
    32: {"name": "Towing: length exceeds 200m or breadth exceeds 25m", "length": (200, 300), "beam": (25, 40), "draught": (4, 8), "sog_range": (0, 12)},
    33: {"name": "Dredging or underwater ops", "length": (30, 150), "beam": (8, 25), "draught": (3, 10), "sog_range": (0, 8)},
    34: {"name": "Diving ops", "length": (15, 80), "beam": (4, 12), "draught": (2, 5), "sog_range": (0, 6)},
    35: {"name": "Military ops", "length": (50, 300), "beam": (10, 40), "draught": (4, 15), "sog_range": (15, 35)},
    36: {"name": "Sailing", "length": (10, 100), "beam": (3, 20), "draught": (1, 8), "sog_range": (0, 15)},
    37: {"name": "Pleasure Craft", "length": (8, 80), "beam": (2, 15), "draught": (1, 4), "sog_range": (5, 25)},
    60: {"name": "Passenger", "length": (100, 362), "beam": (20, 65), "draught": (6, 10), "sog_range": (12, 25)},
    70: {"name": "Cargo", "length": (80, 400), "beam": (12, 59), "draught": (5, 18), "sog_range": (10, 22)},
    80: {"name": "Tanker", "length": (100, 380), "beam": (16, 68), "draught": (8, 22), "sog_range": (8, 16)},
}

NAV_STATUS_NAMES = [
    "Under way using engine",
    "At anchor", 
    "Not under command",
    "Restricted manoeuvrability",
    "Constrained by her draught",
    "Moored",
    "Aground",
    "Engaged in fishing",
    "Under way sailing",
    "Reserved for future amendment of navigational status for HSC",
    "Reserved for future amendment of navigational status for WIG",
    "Reserved for future use",
    "Reserved for future use", 
    "Reserved for future use",
    "AIS-SART is active",
    "Not defined (default)"
]

@track_performance
def find_nearest_port(ship_lat: float, ship_lon: float) -> Dict:
    if not PORTS_DATABASE:
        logger.warning("No ports database, using default Singapore port")
        return {'CITY': 'Singapore', 'COUNTRY': 'Singapore', 'LATITUDE': 1.2966, 'LONGITUDE': 103.7764}
    
    try:
        min_distance = float('inf')
        nearest_port = None
        
        for port in PORTS_DATABASE:
            try:
                port_lat = float(port['LATITUDE'])
                port_lon = float(port['LONGITUDE'])
                distance = calculate_distance(ship_lat, ship_lon, port_lat, port_lon)
                if distance < min_distance:
                    min_distance = distance
                    nearest_port = port
            except (ValueError, KeyError, TypeError):
                continue
        
        return nearest_port if nearest_port else PORTS_DATABASE[0]
        
    except Exception as e:
        logger.error(f"Error in find_nearest_port: {e}")
        return PORTS_DATABASE[0] if PORTS_DATABASE else {
            'CITY': 'Singapore', 'COUNTRY': 'Singapore', 
            'LATITUDE': 1.2966, 'LONGITUDE': 103.7764
        }

@lru_cache(maxsize=5000)
def calculate_cog(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    delta_lat = math.radians(lat2 - lat1)
    delta_lon = math.radians(lon2 - lon1)
    
    COG_rad = math.atan2(delta_lon, delta_lat)
    COG_deg = math.degrees(COG_rad)
    
    COG = (COG_deg + 360) % 360
    return round(COG, 1)

def calculate_sog_with_noise(base_SOG: float, noise_factor: float = 0.1) -> float:
    noise = random.uniform(-noise_factor * base_SOG, noise_factor * base_SOG)
    new_SOG = max(0, base_SOG + noise)
    return round(new_SOG, 1)

def generate_base_ship(vessel_data: Dict) -> Dict:
    real_IMO = vessel_data['IMO'] if vessel_data.get('IMO') else str(random.randint(1000000, 9999999))
    real_MMSI = vessel_data['MMSI']
    real_VesselName = vessel_data['VesselName']
    
    VesselType_code = 70
    ship_type_info = SHIP_TYPES.get(VesselType_code, SHIP_TYPES[70])
    
    try:
        real_Draft = float(vessel_data.get('Draft', 0)) if vessel_data.get('Draft') else 0
        if real_Draft > 0:
            Draft = real_Draft
        else:
            Draft = round(random.uniform(*ship_type_info["draught"]), 1)
    except (ValueError, TypeError):
        Draft = round(random.uniform(*ship_type_info["draught"]), 1)
    
    Length = round(random.uniform(*ship_type_info["length"]), 1)
    Width = round(random.uniform(*ship_type_info["beam"]), 1)
    
    CallSign = vessel_data.get('CallSign', None)
    
    return {
        'MMSI': real_MMSI, 'IMO': real_IMO, 'CallSign': CallSign,
        'VesselName': real_VesselName, 'VesselType': VesselType_code,
        'ship_type_name': ship_type_info["name"],
        'Length': Length, 'Width': Width, 'Draft': Draft,
        'ship_type_info': ship_type_info
    }

def calculate_new_position(lat: float, lon: float, COG: float, SOG: float, time_interval_minutes: float = 10) -> Tuple[float, float]:
    if SOG <= 0:
        return lat, lon
    
    time_hours = time_interval_minutes / 60.0
    distance_nm = SOG * time_hours
    course_rad = math.radians(COG)
    R = 3440.065
    
    lat_rad = math.radians(lat)
    lon_rad = math.radians(lon)
    
    new_lat_rad = math.asin(
        math.sin(lat_rad) * math.cos(distance_nm / R) +
        math.cos(lat_rad) * math.sin(distance_nm / R) * math.cos(course_rad)
    )
    
    new_lon_rad = lon_rad + math.atan2(
        math.sin(course_rad) * math.sin(distance_nm / R) * math.cos(lat_rad),
        math.cos(distance_nm / R) - math.sin(lat_rad) * math.sin(new_lat_rad)
    )
    
    new_lat = math.degrees(new_lat_rad)
    new_lon = math.degrees(new_lon_rad)
    
    if new_lon > 180:
        new_lon -= 360
    elif new_lon < -180:
        new_lon += 360
    
    return round(new_lat, 6), round(new_lon, 6)

@track_performance
def generate_ais_batches(vessels: List[Dict], total_batches: int = 100, ships_per_batch: int = 10, reports_per_vessel: int = 500, base_time: datetime = None) -> List[Dict]:
    logger.info(f"Starting AIS generation: {len(vessels)} vessels, {total_batches} batches, {ships_per_batch} ships/batch, {reports_per_vessel} reports/vessel")
    
    if base_time is None:
        base_time = datetime.now() - timedelta(hours=12)
    
    all_ais_data = []
    vessel_states = {}
    moored_vessels = 0
    
    logger.info("Generating initial ocean positions by traffic zones...")
    position_data = generate_positions_by_traffic_zones(len(vessels))
    if len(position_data) < len(vessels):
        logger.warning(f"Only {len(position_data)} positions for {len(vessels)} vessels")
    
    logger.info("Initializing vessel states...")
    for i, vessel in enumerate(vessels):
        base_ship = generate_base_ship(vessel)
        
        if i < len(position_data):
            initial_lat, initial_lon, zone_type, ais_interval = position_data[i]
        else:
            fallback_positions = [
                (25.0, -80.0), (35.0, -40.0), (-10.0, -30.0),
                (10.0, 60.0), (-20.0, 110.0), (35.0, 140.0)
            ]
            initial_lat, initial_lon = random.choice(fallback_positions)
            zone_type = "open_sea_normal"
            ais_interval = 7.0
        
        nearest_port = find_nearest_port(initial_lat, initial_lon)
        dest_lat = float(nearest_port['LATITUDE'])
        dest_lon = float(nearest_port['LONGITUDE'])
        
        initial_COG = calculate_cog(initial_lat, initial_lon, dest_lat, dest_lon)
        
        SOG_range = base_ship['ship_type_info']['sog_range']
        base_SOG = random.uniform(*SOG_range)
        
        if zone_type == "open_sea_slow":
            base_SOG = random.uniform(0.1, 0.4)
        
        vessel_states[base_ship['MMSI']] = {
            **base_ship,
            'current_lat': initial_lat,
            'current_lon': initial_lon,
            'dest_lat': dest_lat,
            'dest_lon': dest_lon,
            'base_SOG': base_SOG,
            'current_SOG': base_SOG,
            'current_COG': initial_COG,
            'last_lat': initial_lat,
            'last_lon': initial_lon,
            'Status': "Under way using engine",
            'next_report_time': base_time,
            'is_moored': False,
            'zone_type': zone_type,
            'ais_interval_minutes': ais_interval
        }
    
    logger.info(f"Initialized {len(vessel_states)} vessel states")
    
    used_vessels = set()

    for batch_num in range(total_batches):
        current_time = base_time + timedelta(minutes=batch_num * 30)
        
        logger.info(f"Processing batch {batch_num + 1}/{total_batches} at {current_time.strftime('%H:%M')}")
        
        batch_size = ships_per_batch
        logger.info(f"Batch {batch_num + 1} size: {batch_size} vessels")
        
        available_vessels = []
        for MMSI, state in vessel_states.items():
            if MMSI not in used_vessels:
                available_vessels.append(MMSI)
        
        if len(available_vessels) < batch_size:
            logger.warning(f"Only {len(available_vessels)} unused vessels available, but need {batch_size}")
            batch_size = len(available_vessels)
        
        if not available_vessels:
            logger.warning(f"No unused vessels available for batch {batch_num + 1}")
            continue
        
        selected_vessels = random.sample(available_vessels, batch_size)
        
        used_vessels.update(selected_vessels)
        
        logger.info(f"Selected {len(selected_vessels)} new vessels for batch {batch_num + 1}")
        logger.info(f"Total used vessels so far: {len(used_vessels)}")
        
        for vessel_index, MMSI in enumerate(selected_vessels):
            vessel_state = vessel_states[MMSI]
            ais_interval = vessel_state.get('ais_interval_minutes', 5.0)
            zone_type = vessel_state.get('zone_type', 'open_sea_normal')
            
            num_reports = reports_per_vessel
            logger.debug(f"Vessel {MMSI} ({zone_type}) will generate {num_reports} reports every {ais_interval} minutes")
            
            for report_num in range(num_reports):
                report_time = current_time + timedelta(minutes=report_num * ais_interval)
                
                time_diff_minutes = ais_interval
                
                distance_to_dest = calculate_distance(
                    vessel_state['current_lat'], vessel_state['current_lon'],
                    vessel_state['dest_lat'], vessel_state['dest_lon']
                )
                
                if distance_to_dest > 5.0:
                    dest_bearing = calculate_cog(
                        vessel_state['current_lat'], vessel_state['current_lon'],
                        vessel_state['dest_lat'], vessel_state['dest_lon']
                    )
                    
                    course_diff = dest_bearing - vessel_state['current_COG']
                    if course_diff > 180:
                        course_diff -= 360
                    elif course_diff < -180:
                        course_diff += 360
                    
                    correction = course_diff * 0.3 + random.uniform(-5, 5)
                    vessel_state['current_COG'] = (vessel_state['current_COG'] + correction) % 360
                    
                    if vessel_state['current_SOG'] > 0 and time_diff_minutes > 0:
                        new_lat, new_lon = calculate_new_position(
                            vessel_state['current_lat'],
                            vessel_state['current_lon'],
                            vessel_state['current_COG'],
                            vessel_state['current_SOG'],
                            time_diff_minutes
                        )
                        
                        if not is_point_on_land(new_lat, new_lon):
                            vessel_state['last_lat'] = vessel_state['current_lat']
                            vessel_state['last_lon'] = vessel_state['current_lon']
                            vessel_state['current_lat'] = new_lat
                            vessel_state['current_lon'] = new_lon
                        else:
                            vessel_state['current_COG'] = (vessel_state['current_COG'] + random.randint(45, 135)) % 360
                            logger.debug(f"Vessel {MMSI} avoided land position ({new_lat}, {new_lon})")
                else:
                    vessel_state['Status'] = "At anchor"
                    vessel_state['current_SOG'] = 0
                    vessel_state['current_lat'] = vessel_state['dest_lat'] + random.uniform(-0.005, 0.005)
                    vessel_state['current_lon'] = vessel_state['dest_lon'] + random.uniform(-0.005, 0.005)
                
                movement_distance = calculate_distance(
                    vessel_state['last_lat'], vessel_state['last_lon'],
                    vessel_state['current_lat'], vessel_state['current_lon']
                )
                
                if movement_distance > 0.1:
                    actual_COG = calculate_cog(
                        vessel_state['last_lat'], vessel_state['last_lon'],
                        vessel_state['current_lat'], vessel_state['current_lon']
                    )
                    vessel_state['current_COG'] = actual_COG
                
                vessel_state['current_SOG'] = calculate_sog_with_noise(vessel_state['base_SOG'])
                
                HEADING = (vessel_state['current_COG'] + random.uniform(-15, 15)) % 360
                
                if vessel_state['Status'] in ["At anchor", "Moored"]:
                    ROT = 0
                else:
                    ROT = round(random.uniform(-3, 3), 1)
                
                ais_record = {
                    'MMSI': vessel_state['MMSI'],
                    'Status': vessel_state['Status'],
                    'ROT': ROT,
                    'SOG': vessel_state['current_SOG'],
                    'LAT': vessel_state['current_lat'],
                    'LON': vessel_state['current_lon'],
                    'COG': vessel_state['current_COG'],
                    'HEADING': round(HEADING, 1),
                    'IMO': vessel_state.get('IMO', ''),
                    'VesselName': vessel_state['VesselName'],
                    'CallSign': vessel_state['CallSign'],
                    'VesselType': vessel_state['VesselType'],
                    'Draft': vessel_state['Draft'],
                    'Width': vessel_state['Width'],
                    'Length': vessel_state['Length'],
                    'BaseDateTime': report_time.strftime('%Y-%m-%d %H:%M:%S'),
                    'TransiverClass': 'AIS'
                }
                
                all_ais_data.append(ais_record)
                
                vessel_state['last_update_time'] = report_time
    
    logger.info(f"Batch processing complete: {len(all_ais_data)} records generated")
    logger.info(f"Final status: {moored_vessels} vessels currently moored")
    return all_ais_data

@track_performance
def save_ais_to_csv(ais_data: List[Dict], filename: str = 'enhanced_ais_data.csv'):
    logger.info(f"Saving {len(ais_data)} AIS records to {filename}")
    
    if not ais_data:
        logger.warning("No AIS data to save")
        return
    
    desired_fields = [
        'MMSI', 'Status', 'ROT', 'SOG', 'LAT', 'LON', 'COG', 'HEADING',
        'IMO', 'VesselName', 'CallSign', 'VesselType', 'Draft', 'Width', 'Length',
        'BaseDateTime', 'TransiverClass'
    ]
    
    try:
        with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=desired_fields)
            writer.writeheader()
            writer.writerows(ais_data)
        
        logger.info(f"Successfully saved {len(ais_data)} AIS records to {filename}")
        
    except Exception as e:
        logger.error(f"Error saving to CSV: {e}")
        raise

def print_performance_summary(start_time: float, ais_data: List[Dict], vessels: List[Dict]):
    total_time = time.time() - start_time
    
    print("\n" + "=" * 60)
    print("PERFORMANCE SUMMARY")
    print("=" * 60)
    print(f"  Total execution time: {total_time:.2f} seconds")
    print(f"Vessels processed: {len(vessels)}")
    print(f"AIS records generated: {len(ais_data):,}")
    print(f"Records per second: {len(ais_data)/total_time:.1f}")
    print(f"Average records per vessel: {len(ais_data)/len(vessels):.1f}")
    
    status_counts = {}
    for record in ais_data:
        status = record['Status']
        status_counts[status] = status_counts.get(status, 0) + 1
    
    print(f"\nFinal vessel status breakdown:")
    for status, count in sorted(status_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {status}: {count} ({count/len(ais_data)*100:.1f}%)")
    
    print("=" * 60)

@track_performance
def main():
    main_start_time = time.time()
    
    NUM_BATCHES = 10
    SHIPS_PER_BATCH = 50
    REPORTS_PER_VESSEL = 1000
    
    print("Enhanced AIS Vessel Tracking Data Generator")
    print("=" * 60)
    print(f"Configuration:")
    print(f"   • Batches: {NUM_BATCHES}")
    print(f"   • Ships per batch: {SHIPS_PER_BATCH}")
    print(f"   • Reports per vessel: {REPORTS_PER_VESSEL}")
    print("=" * 60)
    
    if not VESSEL_DATABASE:
        logger.error("No vessel data loaded. Please ensure 'imo-vessel-codes.csv' exists.")
        return
    
    logger.info(f"Available data:")
    logger.info(f"   • Vessels: {len(VESSEL_DATABASE)}")
    logger.info(f"   • MMSI codes: {len(MMSI_CODES)}")
    logger.info(f"   • Callsign codes: {len(CALLSIGN_CODES)}")
    logger.info(f"   • Land polygons: {len(LAND_POLYGONS)}")
    
    num_vessels = min(SHIPS_PER_BATCH * NUM_BATCHES, len(VESSEL_DATABASE))
    logger.info(f"Processing {num_vessels} vessels...")
    selected_vessels = random.sample(VESSEL_DATABASE, num_vessels)
    
    logger.info("Starting AIS data generation...")
    base_time = datetime.now() - timedelta(hours=2)
    
    logger.info(f"Simulating {NUM_BATCHES} batches with 30-minute intervals starting from {base_time.strftime('%Y-%m-%d %H:%M')}")
    logger.info("Traffic Zone System: 50% high-traffic (3min), 40% open-sea normal (7min), 10% slow <0.5kts (3min)")
    logger.info(f"Big Data System: Each vessel reports {REPORTS_PER_VESSEL}-{REPORTS_PER_VESSEL*3} times based on zone-specific intervals, no vessel reuse")
    
    ais_data = generate_ais_batches(
        selected_vessels, 
        total_batches=NUM_BATCHES, 
        ships_per_batch=SHIPS_PER_BATCH, 
        reports_per_vessel=REPORTS_PER_VESSEL, 
        base_time=base_time
    )
    
    if not ais_data:
        logger.error("No AIS data was generated!")
        return
    
    csv_filename = 'enhanced_ais_data.csv'
    save_ais_to_csv(ais_data, csv_filename)
    
    print_performance_summary(main_start_time, ais_data, selected_vessels)
    
    print(f"\nGENERATION COMPLETE!")
    print(f"Total AIS records: {len(ais_data):,}")
    print(f"Data saved to: {csv_filename}")
    print(f"Total time: {time.time() - main_start_time:.2f} seconds")
    
    launch_map = input("\nWould you like to launch the interactive Streamlit map? (y/n): ").strip().lower()
    if launch_map == 'y':
        create_and_launch_streamlit_map(csv_filename)

def create_and_launch_streamlit_map(csv_filename: str = 'enhanced_ais_data.csv'):
    import subprocess
    import sys
    
    streamlit_code = '''import streamlit as st
import pandas as pd
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
from datetime import datetime

st.set_page_config(page_title="AIS Vessel Tracking", layout="wide", initial_sidebar_state="expanded")

st.title("🌊 AIS Vessel Tracking System")

@st.cache_data
def load_ais_data(filename='enhanced_ais_data.csv'):
    try:
        df = pd.read_csv(filename)
        return df
    except FileNotFoundError:
        st.error(f"File {filename} not found. Please generate AIS data first.")
        return None

df = load_ais_data()

if df is not None:
    st.sidebar.header("📊 Fleet Statistics")
    
    total_records = len(df)
    unique_vessels = df['MMSI'].nunique()
    avg_records_per_vessel = total_records / unique_vessels if unique_vessels > 0 else 0
    
    st.sidebar.metric("Total Records", f"{total_records:,}")
    st.sidebar.metric("Unique Vessels", unique_vessels)
    st.sidebar.metric("Avg Records/Vessel", f"{avg_records_per_vessel:.0f}")
    
    st.sidebar.header("🎛️ Filters")
    
    status_options = ['All'] + sorted(df['Status'].unique().tolist())
    selected_status = st.sidebar.selectbox("Vessel Status", status_options)
    
    vessel_type_options = ['All'] + sorted(df['VesselType'].unique().tolist())
    selected_vessel_type = st.sidebar.selectbox("Vessel Type", vessel_type_options)
    
    sog_range = st.sidebar.slider(
        "Speed Over Ground (SOG)",
        float(df['SOG'].min()),
        float(df['SOG'].max()),
        (float(df['SOG'].min()), float(df['SOG'].max()))
    )
    
    show_tracks = st.sidebar.checkbox("Show Vessel Tracks", value=True)
    cluster_markers = st.sidebar.checkbox("Cluster Markers", value=False)
    
    filtered_df = df.copy()
    
    if selected_status != 'All':
        filtered_df = filtered_df[filtered_df['Status'] == selected_status]
    
    if selected_vessel_type != 'All':
        filtered_df = filtered_df[filtered_df['VesselType'] == selected_vessel_type]
    
    filtered_df = filtered_df[
        (filtered_df['SOG'] >= sog_range[0]) & 
        (filtered_df['SOG'] <= sog_range[1])
    ]
    
    st.sidebar.markdown("---")
    st.sidebar.header("📈 Status Breakdown")
    status_counts = filtered_df['Status'].value_counts()
    for status, count in status_counts.items():
        percentage = (count / len(filtered_df)) * 100
        st.sidebar.write(f"**{status}**: {count} ({percentage:.1f}%)")
    
    latest_positions = filtered_df.sort_values('BaseDateTime').groupby('MMSI').last().reset_index()
    
    color_map = {
        'Under way using engine': 'green',
        'At anchor': 'orange',
        'Moored': 'red',
        'Not under command': 'gray',
        'Restricted manoeuvrability': 'yellow',
    }
    
    if len(latest_positions) > 0:
        center_lat = latest_positions['LAT'].mean()
        center_lon = latest_positions['LON'].mean()
    else:
        center_lat = 0
        center_lon = 0
    
    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=3,
        tiles='OpenStreetMap'
    )
    
    if show_tracks:
        for mmsi in filtered_df['MMSI'].unique():
            vessel_data = filtered_df[filtered_df['MMSI'] == mmsi].sort_values('BaseDateTime')
            if len(vessel_data) > 1:
                points = vessel_data[['LAT', 'LON']].values.tolist()
                status = vessel_data.iloc[-1]['Status']
                color = color_map.get(status, 'blue')
                
                folium.PolyLine(
                    points,
                    color=color,
                    weight=2,
                    opacity=0.6,
                    popup=f"MMSI: {mmsi}"
                ).add_to(m)
    
    if cluster_markers:
        marker_cluster = MarkerCluster().add_to(m)
        add_to_map = marker_cluster
    else:
        add_to_map = m
    
    for idx, row in latest_positions.iterrows():
        color = color_map.get(row['Status'], 'blue')
        
        popup_html = f"""
        <div style="font-family: Arial; font-size: 12px; width: 200px;">
            <h4 style="margin: 0 0 10px 0;">🚢 {row['VesselName']}</h4>
            <table style="width: 100%; border-collapse: collapse;">
                <tr><td><b>MMSI:</b></td><td>{row['MMSI']}</td></tr>
                <tr><td><b>Status:</b></td><td>{row['Status']}</td></tr>
                <tr><td><b>Type:</b></td><td>{row['VesselType']}</td></tr>
                <tr><td><b>SOG:</b></td><td>{row['SOG']:.1f} kts</td></tr>
                <tr><td><b>COG:</b></td><td>{row['COG']:.1f}°</td></tr>
                <tr><td><b>Heading:</b></td><td>{row['HEADING']:.1f}°</td></tr>
                <tr><td><b>CallSign:</b></td><td>{row['CallSign']}</td></tr>
                <tr><td><b>Time:</b></td><td>{row['BaseDateTime']}</td></tr>
            </table>
        </div>
        """
        
        icon_map = {
            'green': '🟢',
            'orange': '🟠', 
            'red': '🔴',
            'gray': '⚫',
            'yellow': '🟡'
        }
        
        folium.Marker(
            location=[row['LAT'], row['LON']],
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{row['VesselName']} ({row['MMSI']})",
            icon=folium.Icon(color=color, icon='ship', prefix='fa')
        ).add_to(add_to_map)
    
    st_folium(m, width=1400, height=600)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("🚢 Top Vessels by Records")
        top_vessels = filtered_df['VesselName'].value_counts().head(10)
        st.dataframe(top_vessels, use_container_width=True)
    
    with col2:
        st.subheader("📍 Latest Positions")
        display_cols = ['MMSI', 'VesselName', 'Status', 'SOG', 'LAT', 'LON', 'BaseDateTime']
        st.dataframe(
            latest_positions[display_cols].head(10),
            use_container_width=True,
            hide_index=True
        )
    
    with col3:
        st.subheader("📊 Vessel Type Distribution")
        type_counts = filtered_df['VesselType'].value_counts()
        st.bar_chart(type_counts)
    
    st.markdown("---")
    st.subheader("📋 Detailed Data View")
    
    search_mmsi = st.text_input("Search by MMSI", "")
    if search_mmsi:
        search_results = filtered_df[filtered_df['MMSI'].astype(str).str.contains(search_mmsi)]
        st.write(f"Found {len(search_results)} records")
        st.dataframe(search_results, use_container_width=True, hide_index=True)
    else:
        st.dataframe(filtered_df.head(100), use_container_width=True, hide_index=True)
    
    st.sidebar.markdown("---")
    st.sidebar.header("📥 Export Data")
    csv = filtered_df.to_csv(index=False)
    st.sidebar.download_button(
        label="Download Filtered Data (CSV)",
        data=csv,
        file_name=f"ais_filtered_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    ### Legend
    🟢 **Under way using engine**  
    🟠 **At anchor**  
    🔴 **Moored**  
    ⚫ **Not under command**  
    🟡 **Restricted manoeuvrability**
    """)

else:
    st.warning("⚠️ No AIS data available. Please run main.py to generate data first.")
    st.info("Run: `python main.py` to generate AIS data")
'''
    
    temp_streamlit_file = '_temp_ais_map.py'
    try:
        with open(temp_streamlit_file, 'w', encoding='utf-8') as f:
            f.write(streamlit_code)
        
        logger.info(f"Launching Streamlit map visualization...")
        logger.info(f"The map will open in your default browser at http://localhost:8501")
        logger.info(f"Press Ctrl+C in the terminal to stop the server")
        
        subprocess.run([sys.executable, '-m', 'streamlit', 'run', temp_streamlit_file])
        
    except FileNotFoundError:
        logger.error("Streamlit is not installed. Install it with: pip install streamlit pandas folium streamlit-folium")
    except KeyboardInterrupt:
        logger.info("\nStreamlit server stopped")
    except Exception as e:
        logger.error(f"Error launching Streamlit: {e}")

if __name__ == "__main__":
    main()
