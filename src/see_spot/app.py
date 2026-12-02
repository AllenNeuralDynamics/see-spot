from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from datetime import datetime
from see_spot import ng_utils
from see_spot import __version__
import math
import uvicorn
import logging
import os
from pathlib import Path
import polars as pl
import pandas as pd
import itertools
from typing import List, Tuple, Dict, Any
import yaml

# Import your modules
from see_spot.s3_handler import s3_handler
from see_spot.logging_config import setup_logging
from see_spot.s3_utils import (
    find_unmixed_spots_file, find_related_files,
    load_ratios_from_s3, load_summary_stats_from_s3,
    load_processing_manifest_from_s3, load_and_merge_spots_from_s3,
    find_processing_manifest, detect_tile_structure, extract_tile_suffix
)


def _sanitize_json(obj):
    """Recursively replace NaN/Inf with None so the response is JSON-compliant."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# Initialize logging using central utility (idempotent)
setup_logging(os.getenv("SEE_SPOT_LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


def load_config():
    """Load configuration from file with precedence: env var > config file > defaults"""
    config_paths = [
        os.getenv('SEESPOT_CONFIG'),
        str(Path.home() / '.seespot' / 'config.yaml'),
        str(Path('/etc/seespot/config.yaml')),
    ]

    # Get a logger for this function (avoid using module-level logger during import)
    config_logger = logging.getLogger(__name__)

    for config_path in config_paths:
        if config_path and Path(config_path).exists():
            try:
                with open(config_path, 'r') as f:
                    loaded_config = yaml.safe_load(f)
                    # Handle empty YAML files (yaml.safe_load returns None for empty files)
                    if loaded_config is None:
                        config_logger.warning(f"Config file at {config_path} is empty, using defaults")
                        continue
                    config_logger.info(f"Loaded configuration from: {config_path}")
                    return loaded_config
            except Exception as e:
                config_logger.warning(f"Failed to load config from {config_path}: {e}")

    # Return defaults if no config file found
    config_logger.info("No config file found, using defaults")
    return {
        'cache_dir': str(Path.home() / '.seespot' / 'cache'),
        'server': {'host': '0.0.0.0', 'port': 5555},
        'aws': {}
    }


# Load config
config = load_config()

# Get S3 cache directory from config or environment
S3_CACHE_BASE = os.getenv('SEESPOT_CACHE_DIR') or config.get('cache_dir', str(Path.home() / '.seespot' / 'cache'))
S3_CACHE_BASE = Path(S3_CACHE_BASE).expanduser()

app = FastAPI()

# Get the directory of the current file (app.py)
current_file_dir = Path(__file__).parent
static_dir = current_file_dir / "static"
templates_dir = current_file_dir / "templates"

# Mount static files
app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)

# Bleed-through diagnostics page and its API
from see_spot.bleedthrough_api import router as bleedthrough_router  # noqa: E402

app.include_router(bleedthrough_router)

# spim-blind-unmixing outputs on the same page ("Pipeline result" mode)
from see_spot.pipeline_view import router as pipeline_router  # noqa: E402

app.include_router(pipeline_router)

# Configuration for the spots data
S3_BUCKET = os.getenv('SEESPOT_BUCKET') or config.get('aws', {}).get('bucket', 'aind-open-data')
DATA_PREFIX = None  # No dataset loaded by default - user must select one
SAMPLE_SIZE = 5000

# In-memory cache for DataFrame to avoid reloading on every request
df_cache = {
    "data": None,
    "last_loaded": None,
    "target_key": None,
    "processing_manifest": None,
    "spot_channels_from_manifest": None,
    "sankey_data": None,  # Cache Sankey data to avoid recalculation
    "unmixed_spots_filename": None  # Store unmixed spots filename for neuroglancer logic
}


def get_channel_pairs(df: pl.DataFrame) -> List[Tuple[str, str]]:
    """Extracts channel pairs from intensity column names."""
    intensity_cols = [col for col in df.columns if col.endswith('_intensity')]
    channels = sorted([col.split('_')[1] for col in intensity_cols])
    return list(itertools.combinations(channels, 2))


def calculate_sankey_data_from_polars(df_polars: pl.DataFrame) -> Dict[str, Any]:
    """
    Calculate Sankey diagram data directly from Polars DataFrame for maximum performance.
    
    Args:
        df_polars: Polars DataFrame with all spots
        
    Returns:
        Dictionary containing nodes and links for Sankey diagram
    """
    logger.info(f"Calculating Sankey data from {df_polars.height} total spots using native Polars")
    
    # Handle removed/none spots efficiently
    df_processed = df_polars.with_columns([
        pl.when(
            (pl.col('unmixed_chan').is_null()) |
            (pl.col('unmixed_chan') == 'none') |
            (pl.col('unmixed_chan') == '')
        ).then(pl.lit('Removed'))
        .otherwise(pl.col('unmixed_chan'))
        .alias('final_chan')
    ])
    
    # Count flows efficiently using group_by
    flow_counts = (
        df_processed
        .group_by(['chan', 'final_chan'])
        .agg(pl.len().alias('count'))
        .sort(['chan', 'final_chan'])
    )
    
    # Get unique channels efficiently
    original_channels = df_processed.select(pl.col('chan').unique().sort()).to_series().to_list()
    final_channels = df_processed.select(pl.col('final_chan').unique().sort()).to_series().to_list()
    
    # Sort final channels to put 'Removed' last
    final_channels = sorted(final_channels, key=lambda x: (x == 'Removed', x))
    
    logger.info(f"Found {len(original_channels)} original channels and {len(final_channels)} final channels")
    
    # Create nodes for Sankey diagram
    nodes = []
    
    # Add original channel nodes (sources)
    for chan in original_channels:
        nodes.append({
            "name": f"{chan} (Original)",
            "category": "original",
            "channel": chan
        })
    
    # Add final channel nodes (targets)
    for chan in final_channels:
        nodes.append({
            "name": f"{chan} (Final)",
            "category": "final",
            "channel": chan
        })
    
    # Create links for Sankey diagram
    links = []
    total_spots = df_polars.height
    min_threshold = max(5, int(total_spots * 0.001))  # At least 5 spots or 0.1% of data
    
    # Convert Polars result to Python for processing
    flow_data = flow_counts.to_dicts()
    
    for flow in flow_data:
        count = flow['count']
        if count >= min_threshold:  # Only include significant flows
            original = flow['chan']
            final = flow['final_chan']
            
            flow_type = "unchanged" if original == final else ("removed" if final == "Removed" else "reassigned")
            
            links.append({
                "source": f"{original} (Original)",
                "target": f"{final} (Final)",
                "value": count,
                "flow_type": flow_type,
                "percentage": round((count / total_spots) * 100, 2)
            })
    
    logger.info(f"Created Sankey data: {len(nodes)} nodes, {len(links)} links (threshold: {min_threshold})")
    
    return {
        "nodes": nodes,
        "links": links,
        "total_spots": total_spots,
        "threshold_used": min_threshold
    }


def calculate_sankey_data(df: Any) -> Dict[str, Any]:
    """
    Calculate Sankey diagram data from the full dataset showing flows from original to final channels.
    Optimized using Polars for better performance.
    
    Args:
        df: Full pandas DataFrame with all spots
        
    Returns:
        Dictionary containing nodes and links for Sankey diagram
    """
    logger.info(f"Calculating Sankey data from {len(df)} total spots using Polars optimization")
    
    # Convert to Polars for faster processing
    df_polars = pl.from_pandas(df[['chan', 'unmixed_chan']].copy())
    
    # Handle removed/none spots efficiently
    df_polars = df_polars.with_columns([
        pl.when(
            (pl.col('unmixed_chan').is_null()) |
            (pl.col('unmixed_chan') == 'none') |
            (pl.col('unmixed_chan') == '')
        ).then(pl.lit('Removed'))
        .otherwise(pl.col('unmixed_chan'))
        .alias('final_chan')
    ])
    
    # Count flows efficiently using group_by
    flow_counts = (
        df_polars
        .group_by(['chan', 'final_chan'])
        .agg(pl.len().alias('count'))
        .sort(['chan', 'final_chan'])
    )
    
    # Get unique channels
    original_channels = df_polars.select(pl.col('chan').unique().sort()).to_series().to_list()
    final_channels = df_polars.select(pl.col('final_chan').unique().sort()).to_series().to_list()
    
    # Sort final channels to put 'Removed' last
    final_channels = sorted(final_channels, key=lambda x: (x == 'Removed', x))
    
    logger.info(f"Found {len(original_channels)} original channels and {len(final_channels)} final channels")
    
    # Create nodes for Sankey diagram
    nodes = []
    
    # Add original channel nodes (sources)
    for chan in original_channels:
        nodes.append({
            "name": f"{chan} (Original)",
            "category": "original",
            "channel": chan
        })
    
    # Add final channel nodes (targets)
    for chan in final_channels:
        nodes.append({
            "name": f"{chan} (Final)",
            "category": "final",
            "channel": chan
        })
    
    # Create links for Sankey diagram
    links = []
    total_spots = len(df)
    min_threshold = max(5, int(total_spots * 0.001))  # At least 5 spots or 0.1% of data
    
    # Convert Polars result to Python for processing
    flow_data = flow_counts.to_dicts()
    
    for flow in flow_data:
        count = flow['count']
        if count >= min_threshold:  # Only include significant flows
            original = flow['chan']
            final = flow['final_chan']
            
            flow_type = "unchanged" if original == final else ("removed" if final == "Removed" else "reassigned")
            
            links.append({
                "source": f"{original} (Original)",
                "target": f"{final} (Final)",
                "value": count,
                "flow_type": flow_type,
                "percentage": round((count / total_spots) * 100, 2)
            })
    
    logger.info(f"Created Sankey data: {len(nodes)} nodes, {len(links)} links (threshold: {min_threshold})")
    
    return {
        "nodes": nodes,
        "links": links,
        "total_spots": total_spots,
        "threshold_used": min_threshold
    }


@app.get("/api/real_spots_data")
async def get_real_spots_data(
    sample_size: int = SAMPLE_SIZE,
    force_refresh: bool = False,
    valid_spots_only: bool = False,
    sampling_type: str = "class_balanced",
    display_chan: str = "mixed"
):
    logger.info(f"Real spots data requested with sample size: {sample_size}, "
                f"force_refresh: {force_refresh}, valid_spots_only: {valid_spots_only}, "
                f"sampling_type: {sampling_type}, display_chan: {display_chan}")

    # Check if a dataset has been selected
    if DATA_PREFIX is None:
        logger.info("No dataset selected - returning empty response")
        return JSONResponse(
            status_code=200,
            content={
                "no_dataset_selected": True,
                "message": "Please select a dataset from the Dataset Management panel"
            }
        )

    # Detect if this is a tile dataset at the beginning - needed for all operations
    import re
    tile_pattern = re.compile(r'_X_\d+_Y_\d+_Z_\d+$')
    tile_folder = None
    base_dataset_name = DATA_PREFIX
    
    if tile_pattern.search(DATA_PREFIX):
        # Extract tile suffix and reconstruct tile folder name
        parts = DATA_PREFIX.rsplit('_', 6)  # Split last 6 parts (X_####_Y_####_Z_####)
        if len(parts) > 1:
            base_dataset_name = parts[0]
            tile_suffix = '_'.join(parts[1:])
            tile_folder = f"Tile_{tile_suffix}"
            logger.info(f"Detected tile dataset: base={base_dataset_name}, tile={tile_folder}")

    # Check if we can use cached DataFrame
    if not force_refresh and df_cache["data"] is not None:
        logger.info(f"Using cached DataFrame from {df_cache['last_loaded']}. Shape: {df_cache['data'].shape}")
        df = df_cache["data"]
        # Load manifest and channels from cache if available, or re-fetch
        processing_manifest = df_cache.get("processing_manifest")
        spot_channels_from_manifest = df_cache.get("spot_channels_from_manifest")
        
        if not processing_manifest or not spot_channels_from_manifest:
            # Find manifest in base dataset folder
            manifest_key = find_processing_manifest(S3_BUCKET, base_dataset_name)
            if not manifest_key:
                logger.error(f"Could not find processing_manifest.json for dataset {base_dataset_name}")
                spot_channels_from_manifest = []
            else:
                logger.info(f"Attempting to load processing manifest from: s3://{S3_BUCKET}/{manifest_key}")
                processing_manifest = load_processing_manifest_from_s3(S3_BUCKET, manifest_key)
            if processing_manifest and "spot_channels" in processing_manifest:
                spot_channels_from_manifest = processing_manifest["spot_channels"]
                df_cache["processing_manifest"] = processing_manifest
                df_cache["spot_channels_from_manifest"] = spot_channels_from_manifest
                logger.info(f"Loaded spot channels from manifest: {spot_channels_from_manifest}")
            else:
                logger.error(
                    f"Could not load processing manifest or find 'spot_channels'. "
                    f"Manifest: {processing_manifest}"
                )
                spot_channels_from_manifest = []
    else:
        # Need to load DataFrame from S3
        # 1. Load processing manifest from base dataset location
        manifest_key = find_processing_manifest(S3_BUCKET, base_dataset_name)
        if not manifest_key:
            logger.error(f"Could not find processing_manifest.json for dataset {base_dataset_name}.")
            return JSONResponse(status_code=500, content={'error': 'Failed to find processing manifest'})
        
        logger.info(f"Attempting to load processing manifest from: s3://{S3_BUCKET}/{manifest_key}")
        processing_manifest = load_processing_manifest_from_s3(S3_BUCKET, manifest_key)

        if not processing_manifest:
            logger.error(f"Could not load processing manifest from {manifest_key}.")
            return JSONResponse(status_code=500, content={'error': 'Failed to load processing manifest'})

        spot_channels_from_manifest = processing_manifest.get("spot_channels", [])
        if not spot_channels_from_manifest:
            logger.warning("No 'spot_channels' found in manifest. Channel pairs might be incomplete.")
        else:
            logger.info(f"Loaded spot channels from manifest: {spot_channels_from_manifest}")

        # 2. Find and load the merged data
        
        unmixed_spots_prefix = f"{base_dataset_name}/image_spot_spectral_unmixing/"
        
        logger.info(f"Loading merged spots data for dataset: {DATA_PREFIX}")
        try:
            df_polars = load_and_merge_spots_from_s3(
                S3_BUCKET,
                DATA_PREFIX,
                unmixed_spots_prefix,
                valid_spots_only,
                tile_folder=tile_folder,
                cache_dir=str(S3_CACHE_BASE)
            )
            if df_polars is None:
                logger.error("Failed to load merged DataFrame from S3/cache.")
                return JSONResponse(status_code=500, content={'error': 'Failed to load spots data'})
            logger.info(f"Loaded merged Polars DataFrame shape: {df_polars.shape}")
            
            # Convert to pandas for frontend compatibility
            df = df_polars.to_pandas()
            logger.info(f"Converted to pandas DataFrame shape: {df.shape}")

            # Update cache
            df_cache["data"] = df
            df_cache["last_loaded"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            df_cache["target_key"] = f"{unmixed_spots_prefix}merged"
            df_cache["processing_manifest"] = processing_manifest
            df_cache["spot_channels_from_manifest"] = spot_channels_from_manifest
            df_cache["sankey_data"] = None  # Clear cached Sankey data when new data is loaded
            logger.info(f"Updated DataFrame cache at {df_cache['last_loaded']}")
        except Exception as e:
            logger.error(f"Exception during DataFrame loading: {e}", exc_info=True)
            return JSONResponse(status_code=500, content={'error': 'Error loading spots data'})

    # 3. Find and load related files (ratios and summary_stats)
    ratios_data = None
    summary_stats_data = None

    # Use base_dataset_name for related files prefix (tile or regular)
    related_files_prefix = f"{base_dataset_name}/image_spot_spectral_unmixing/"
    if tile_folder:
        related_files_prefix = f"{related_files_prefix}{tile_folder}/"
    
    unmixed_target_key = find_unmixed_spots_file(
        S3_BUCKET, related_files_prefix, "unmixed_spots_*.pkl"
    )
    # Store the unmixed spots filename in cache for neuroglancer logic
    if unmixed_target_key:
        df_cache["unmixed_spots_filename"] = Path(unmixed_target_key).name
        logger.info(f"Cached unmixed spots filename: {df_cache['unmixed_spots_filename']}")

    if unmixed_target_key:
        related_files = find_related_files(S3_BUCKET, related_files_prefix, unmixed_target_key)
        logger.info(f"Searching for related files in '{related_files_prefix}'. Found: {related_files}")

        # Load ratios file if found
        if related_files['ratios']:
            ratios_data = load_ratios_from_s3(S3_BUCKET, related_files['ratios'])
            if ratios_data is not None:
                logger.info(f"Loaded ratios matrix with shape: {ratios_data.shape}")
        
        # Load summary stats file if found
        if related_files['summary_stats']:
            summary_stats_df = load_summary_stats_from_s3(S3_BUCKET, related_files['summary_stats'])
            if summary_stats_df is not None:
                logger.info(f"Loaded summary stats with shape: {summary_stats_df.shape}")
                summary_stats_data = summary_stats_df.to_dict(orient='records')
                logger.info(f"Prepared {len(summary_stats_data)} summary stat records")

    # 4. Subsample the data
    if len(df) > sample_size:
        logger.info(f"Subsampling DataFrame from {len(df)} to {sample_size} rows.")
        
        if sampling_type == "class_balanced":
            # Class-balanced sampling: sample equally from each channel
            # Use the appropriate channel column based on display mode
            channel_col = 'chan' if display_chan == 'mixed' else 'unmixed_chan'
            logger.info(f"Using class-balanced sampling on column: {channel_col}")
            
            # Get unique channels and their counts
            unique_channels = df[channel_col].unique()
            num_channels = len(unique_channels)
            samples_per_channel = sample_size // num_channels
            
            logger.info(f"Found {num_channels} unique channels, sampling {samples_per_channel} per channel")
            
            # Sample from each channel
            sampled_dfs = []
            import secrets
            for channel in unique_channels:
                channel_df = df[df[channel_col] == channel]
                n_samples = min(len(channel_df), samples_per_channel)
                random_seed = secrets.randbelow(2**32)
                sampled = channel_df.sample(n=n_samples, random_state=random_seed)
                sampled_dfs.append(sampled)
                logger.info(f"Channel {channel}: sampled {n_samples} from {len(channel_df)} spots")
            
            # Concatenate all samples
            plot_df = pd.concat(sampled_dfs, ignore_index=True)
            
            # If we're short of target sample size, add random samples to fill
            if len(plot_df) < sample_size:
                remaining = sample_size - len(plot_df)
                # Get spots not already sampled
                remaining_df = df[~df.index.isin(plot_df.index)]
                if len(remaining_df) > 0:
                    random_seed = secrets.randbelow(2**32)
                    additional = remaining_df.sample(n=min(remaining, len(remaining_df)), random_state=random_seed)
                    plot_df = pd.concat([plot_df, additional], ignore_index=True)
                    logger.info(f"Added {len(additional)} additional random samples to reach target")
            
            plot_df = plot_df.copy()
            logger.info(f"Class-balanced sampling complete: {len(plot_df)} total samples")
        else:
            # Random sampling
            import secrets
            random_seed = secrets.randbelow(2**32)
            plot_df = df.sample(n=sample_size, random_state=random_seed).copy()
            logger.info(f"Random sampling with seed: {random_seed}")
    else:
        plot_df = df.copy()
    logger.info(f"Plotting DataFrame shape: {plot_df.shape}")

    # Add 'reassigned' column indicating where chan != unmixed_chan
    plot_df['reassigned'] = plot_df['chan'] != plot_df['unmixed_chan']
    logger.info(f"Added 'reassigned' column. {plot_df['reassigned'].sum()} spots were reassigned.")

    # 5. Determine available channels and pairs
    try:
        if spot_channels_from_manifest:
            channels = sorted(spot_channels_from_manifest)
            channel_pairs = list(itertools.combinations(channels, 2))
            logger.info(f"Using channel pairs from manifest: {channel_pairs}")
        else:
            logger.warning("Falling back to deriving channel pairs from DataFrame columns.")
            channel_pairs = get_channel_pairs(pl.from_pandas(plot_df))

        if not channel_pairs:
            logger.error("Could not determine channel pairs from manifest or DataFrame columns.")
            return JSONResponse(status_code=500, content={'error': 'Could not determine channel pairs'})
        logger.info(f"Found channel pairs: {channel_pairs}")
    except Exception as e:
        logger.error(f"Error determining channel pairs: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={'error': 'Error processing channel data'})

    # 6. Prepare data for JSON response
    required_cols = ['spot_id', 'chan', 'r', 'dist', 'unmixed_chan', 'reassigned', 'unmixed_removed']
    intensity_cols = [f'chan_{c}_intensity' for pair in channel_pairs for c in pair]
    all_needed_cols = list(dict.fromkeys(required_cols + intensity_cols))

    # Check if all needed columns exist
    missing_cols = [col for col in all_needed_cols if col not in plot_df.columns]
    if missing_cols:
        logger.error(f"Missing required columns in DataFrame: {missing_cols}")
        return JSONResponse(status_code=500, content={'error': f'Missing columns: {missing_cols}'})

    plot_df_subset = plot_df[all_needed_cols].copy()

    # Create spot details for neuroglancer
    detail_cols = ['spot_id', 'cell_id', 'round', 'z', 'y', 'x']
    available_detail_cols = [col for col in detail_cols if col in plot_df.columns]
    
    # Normalize spot_id to int if float to avoid '63.0' style keys
    if 'spot_id' in plot_df.columns and plot_df['spot_id'].dtype.kind == 'f':
        if plot_df['spot_id'].isna().any():
            logger.warning("spot_id column has NaNs before coercion; keys may be inconsistent")
        logger.info("Coercing float spot_id column to int64 for clean spot_details keys")
        try:
            plot_df['spot_id'] = plot_df['spot_id'].astype('int64')
        except Exception as e:
            logger.error(f"Failed coercing spot_id to int64: {e}")

    if len(available_detail_cols) >= 1:
        logger.info(f"Building spot_details from columns: {available_detail_cols}")
        spot_details_df = plot_df[available_detail_cols].copy()
        # Ensure spot_id is present
        if 'spot_id' not in spot_details_df.columns:
            logger.warning("spot_id column missing; cannot build spot_details")
            spot_details = {}
        else:
            spot_details = {
                str(int(row['spot_id'])): {
                    col: (row[col].item() if hasattr(row[col], 'item') else row[col])
                    for col in available_detail_cols if col != 'spot_id'
                }
                for _, row in spot_details_df.iterrows()
            }
            logger.info(
                "spot_details built: %d entries | sample keys: %s",
                len(spot_details),
                list(spot_details.keys())[:5]
            )
    else:
        spot_details = {}
        logger.warning("Could not create spot_details: required columns not found in DataFrame")

    # 7. Generate fused S3 paths
    base_fuse_path = f"s3://{S3_BUCKET}/{DATA_PREFIX}/image_tile_fusing/fused"

    if spot_channels_from_manifest:
        chs_for_fused_paths = spot_channels_from_manifest
    else:
        logger.warning("Spot channels from manifest not available for generating fused paths.")
        if channel_pairs:
            unique_channels_from_pairs = sorted(list(set(itertools.chain(*channel_pairs))))
            chs_for_fused_paths = unique_channels_from_pairs
        else:
            logger.error("Cannot determine channels for fused paths.")
            chs_for_fused_paths = []

    fused_s3_paths = [f"{base_fuse_path}/channel_{ch}.zarr" for ch in chs_for_fused_paths]
    logger.info(f"Generated fused S3 paths: {fused_s3_paths}")

    # 8. Convert DataFrame to list of records (dictionaries)
    try:
        data_for_frontend = plot_df_subset.to_dict(orient='records')
        # Convert numpy types to native Python types for JSON serialization
        for record in data_for_frontend:
            for key, value in record.items():
                if hasattr(value, 'item'):  # numpy scalar
                    record[key] = value.item()
        logger.info(f"Prepared {len(data_for_frontend)} records for frontend.")
    except Exception as e:
        logger.error(f"Error converting DataFrame to dict: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={'error': 'Error formatting data'})

    # 9. Prepare ratios data for JSON response
    ratios_json = None
    if ratios_data is not None:
        ratios_json = ratios_data.tolist()
        logger.info("Converted ratios matrix to JSON serializable format")

    # 10. Calculate Sankey flow data from full dataset
    sankey_data = None
    
    # Check if we can use cached Sankey data
    if not force_refresh and df_cache.get("sankey_data") is not None:
        logger.info("Using cached Sankey data")
        sankey_data = df_cache["sankey_data"]
    else:
        try:
            # Try to use the most efficient method available
            if 'df_polars' in locals() and df_polars is not None:
                logger.info("Using native Polars DataFrame for Sankey calculation")
                sankey_data = calculate_sankey_data_from_polars(df_polars)
            else:
                logger.info("Converting pandas to Polars for Sankey calculation")
                # For cached data, convert to Polars for faster processing
                if 'chan' in df.columns and 'unmixed_chan' in df.columns:
                    df_polars_temp = pl.from_pandas(df[['chan', 'unmixed_chan']].copy())
                    sankey_data = calculate_sankey_data_from_polars(df_polars_temp)
                else:
                    logger.warning("Required columns not found, falling back to pandas method")
                    sankey_data = calculate_sankey_data(df)  # Use full dataset, not sampled
            
            # Cache the calculated Sankey data
            df_cache["sankey_data"] = sankey_data
            logger.info(f"Calculated and cached Sankey data: {len(sankey_data['nodes'])} nodes, "
                        f"{len(sankey_data['links'])} links")
        except Exception as e:
            logger.error(f"Error calculating Sankey data: {e}", exc_info=True)

    # Cache spot_details and fused_s3_paths for use by other endpoints
    df_cache["spot_details"] = spot_details
    df_cache["fused_s3_paths"] = fused_s3_paths
    logger.info(f"Cached {len(spot_details)} spot_details and {len(fused_s3_paths)} fused_s3_paths")

    # 11. Build the response
    response = {
        "channel_pairs": channel_pairs,
        "spots_data": data_for_frontend,
        "spot_details": spot_details,
        "fused_s3_paths": fused_s3_paths,
        "current_dataset": DATA_PREFIX  # Include current dataset name
    }

    if ratios_json:
        response["ratios"] = ratios_json

    if summary_stats_data:
        response["summary_stats"] = summary_stats_data

    if sankey_data:
        response["sankey_data"] = sankey_data

    return JSONResponse(content=_sanitize_json(response))


@app.post("/api/create-neuroglancer-link")
async def create_neuroglancer_link(request: Request):
    """Creates a neuroglancer link with a point annotation at specified coordinates."""
    # Parse the JSON data from the request
    """const requestData = {
            fused_s3_paths: fusedS3Paths,
            position: [details.x, details.y, details.z, 0],
            point_annotation: [details.x, details.y, details.z, 0.5, 0],
            cell_id: details.cell_id || 42,
            spot_id: spotId,
            annotation_color: "#FFFF00",
            cross_section_scale: 0.2
        };"""
    data = await request.json()
    # Extract the parameters from the request
    cross_section_scale = data.get("cross_section_scale", "0.135")
    spot_id = data.get("spot_id")
    position = data.get("position")
    point_annotation = data.get("point_annotation")
    annotation_color = data.get("annotation_color", "#FFFF00")
    
    # Input validation
    if not position or not point_annotation or not spot_id:
        return JSONResponse(
            status_code=400,
            content={"error": "Missing required parameters: position, point_annotation, or spot_id"}
        )
    # Enhanced logging & dynamic JSON path logic
    unmixed_spots_filename = df_cache.get("unmixed_spots_filename", "<unknown>")
    logger.info(
        "Neuroglancer link request | spot_id=%s | unmixed_spots_file=%s | json_override_env=%s",
        spot_id,
        unmixed_spots_filename,
        os.getenv("SEE_SPOT_NG_JSON_NAME", "<unset>")
    )
    logger.debug(
        "Raw request data keys: %s", ",".join(sorted(data.keys()))
    )
    logger.debug(
        "Position=%s point_annotation=%s annotation_color=%s cross_section_scale=%s",
        position,
        point_annotation,
        annotation_color,
        cross_section_scale,
    )

    # Determine dataset context (tile-specific JSONs live under image_spot_detection)
    import re

    tile_pattern = re.compile(r"_X_\d+_Y_\d+_Z_\d+$")
    tile_match = tile_pattern.search(DATA_PREFIX) if DATA_PREFIX else None
    base_dataset_name = DATA_PREFIX
    tile_folder = None

    if tile_match and DATA_PREFIX:
        parts = DATA_PREFIX.rsplit('_', 6)
        if len(parts) > 1:
            base_dataset_name = parts[0]
            tile_suffix = '_'.join(parts[1:])
            tile_folder = f"Tile_{tile_suffix}"
            logger.info(
                "Detected tile dataset for Neuroglancer request | base=%s tile=%s",
                base_dataset_name,
                tile_folder,
            )

    # Determine JSON file name (env override allowed for non-tile datasets) and full S3 path
    if tile_folder:
        ng_json_filename = f"{tile_folder}_spot_annotation_ng_link.json"
        s3_key_for_json = (
            f"{base_dataset_name}/image_spot_detection/{ng_json_filename}"
        )
        ng_json_path = f"s3://{S3_BUCKET}/{s3_key_for_json}"
        logger.info("Using tile-specific Neuroglancer JSON: %s", ng_json_path)
    else:
        ng_json_filename = os.getenv(
            "SEE_SPOT_NG_JSON_NAME", "phase_correlation_stitching_neuroglancer.json"
        )
        ng_json_path = f"s3://{S3_BUCKET}/{DATA_PREFIX}/{ng_json_filename}"
        s3_key_for_json = f"{DATA_PREFIX}/{ng_json_filename}"  # key relative to bucket
        logger.info("Using default Neuroglancer JSON: %s", ng_json_path)

    # Check existence of JSON on S3 (metadata only) for better diagnostics
    json_metadata = None
    try:
        json_metadata = s3_handler.get_object_metadata(
            s3_key_for_json, bucket_name=S3_BUCKET
        )
        if json_metadata:
            logger.info(
                "Neuroglancer JSON found on S3 (ContentLength=%s LastModified=%s)",
                json_metadata.get("ContentLength"),
                json_metadata.get("LastModified"),
            )
        else:
            logger.warning(
                "Neuroglancer JSON NOT found on S3: s3://%s/%s", S3_BUCKET, s3_key_for_json
            )
    except Exception as meta_err:
        logger.error(
            "Error checking Neuroglancer JSON metadata: %s", meta_err, exc_info=True
        )

    # Decide strategy: prefer JSON-based method when file exists; fall back otherwise
    if tile_folder:
        use_json_method = json_metadata is not None
        if not use_json_method:
            logger.warning(
                "Tile-specific Neuroglancer JSON missing: %s | falling back to direct method",
                ng_json_path,
            )
    else:
        merged_flag = (
            unmixed_spots_filename.lower().find("merged") != -1
            if isinstance(unmixed_spots_filename, str)
            else False
        )
        use_json_method = json_metadata is not None or merged_flag
    logger.info("Use JSON method decision: %s", use_json_method)

    try:
        if use_json_method:
            logger.info(
                "Attempting create_link_from_json(spot_id=%s, path=%s)",
                spot_id,
                ng_json_path,
            )
            try:
                ng_link = ng_utils.create_link_from_json(
                    ng_json_path=ng_json_path,
                    position=position,
                    spot_id=spot_id,
                    point_annotation=point_annotation,
                    annotation_color=annotation_color,
                    spacing=3.0,
                    cross_section_scale=cross_section_scale,
                    hide_existing_annotations=True,
                )
                logger.info("Successfully built Neuroglancer link from JSON")
            except Exception as json_err:
                logger.error(
                    "JSON link creation failed: %s | Falling back to direct method",
                    json_err,
                    exc_info=True,
                )
                use_json_method = False  # force fallback

        if not use_json_method:
            logger.info("Falling back to create_link_no_upload() pathway")
            fused_s3_paths = data.get("fused_s3_paths")
            cell_id = data.get("cell_id", 42)
            if not fused_s3_paths:
                logger.error(
                    "Missing fused_s3_paths for fallback method; cannot proceed"
                )
                return JSONResponse(
                    status_code=400,
                    content={
                        "error": "Missing required parameter: fused_s3_paths for fallback Neuroglancer generation",
                        "attempted_json_path": ng_json_path,
                        "json_exists": json_metadata is not None,
                    },
                )
            ng_link = ng_utils.create_link_no_upload(
                fused_s3_paths,
                annotation_color=annotation_color,
                cross_section_scale=cross_section_scale,
                cell_id=cell_id,
                spot_id=spot_id,
                position=position,
                point_annotation=point_annotation,
            )
            logger.info(
                "Successfully built Neuroglancer link via fallback direct method"
            )

        return {"url": ng_link, "used_json_method": use_json_method}
    except Exception as e:
        logger.error("Error creating neuroglancer link: %s", e, exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "error": f"Failed to create neuroglancer link: {str(e)}",
                "attempted_json_path": ng_json_path,
                "json_exists": json_metadata is not None,
            },
        )


@app.post("/api/create-neuroglancer-multi-annotations")
async def create_neuroglancer_multi_annotations(request: Request):
    """Creates a neuroglancer link with multiple point annotations (max 1000)."""
    try:
        data = await request.json()
        
        # Extract parameters
        spot_ids = data.get("spot_ids", [])
        annotation_color = data.get("annotation_color", "#00FF00")  # Green for SeeSpot
        cross_section_scale = data.get("cross_section_scale", 0.2)
        layer_name = data.get("layer_name", "SeeSpot")
        
        # Validate input
        if not spot_ids or not isinstance(spot_ids, list):
            return JSONResponse(
                status_code=400,
                content={"error": "spot_ids must be a non-empty list"}
            )
        
        # Limit to 1000 annotations
        if len(spot_ids) > 1000:
            logger.warning(f"Limiting annotations from {len(spot_ids)} to 1000")
            spot_ids = spot_ids[:1000]
        
        logger.info(f"Creating Neuroglancer link with {len(spot_ids)} annotations in layer '{layer_name}'")
        
        # Get spot details from cache
        spot_details_cache = df_cache.get("spot_details", {})
        if not spot_details_cache:
            logger.error("No spot details in cache")
            return JSONResponse(
                status_code=400,
                content={"error": "No spot details available in cache. Please load data first."}
            )
        
        logger.debug(f"Cache has {len(spot_details_cache)} spot details")
        logger.debug(f"First few spot_ids from request: {spot_ids[:5]}")
        logger.debug(f"First few keys in cache: {list(spot_details_cache.keys())[:5]}")
        
        # Build annotations list
        annotations = []
        missing_spots = []
        for spot_id in spot_ids:
            # Try both string and int versions of spot_id
            details = None
            if spot_id in spot_details_cache:
                details = spot_details_cache[spot_id]
            elif isinstance(spot_id, str) and spot_id.isdigit():
                # Try converting string to int
                try:
                    int_id = int(spot_id)
                    if int_id in spot_details_cache:
                        details = spot_details_cache[int_id]
                except ValueError:
                    pass
            elif isinstance(spot_id, int):
                # Try converting int to string
                str_id = str(spot_id)
                if str_id in spot_details_cache:
                    details = spot_details_cache[str_id]
            
            if details:
                # Create point annotation with [x, y, z, t, 0] format
                point = [
                    details.get("x", 0),
                    details.get("y", 0),
                    details.get("z", 0),
                    0,  # t dimension
                    0   # additional dimension
                ]
                annotations.append({
                    "spot_id": spot_id,
                    "point": point
                })
                logger.debug(f"Found spot {spot_id}: {point}")
            else:
                missing_spots.append(spot_id)
                logger.debug(f"Missing spot {spot_id}")
        
        if not annotations:
            logger.error(f"No valid spot details found. Missing all {len(missing_spots)} spots")
            return JSONResponse(
                status_code=400,
                content={
                    "error": "No valid spot details found for provided spot_ids",
                    "missing_spots": missing_spots[:10],
                    "cache_sample_keys": list(spot_details_cache.keys())[:10]
                }
            )
        
        if missing_spots:
            logger.warning(f"Missing spot details for {len(missing_spots)} spots: {missing_spots[:10]}...")
        
        # Get fused S3 paths from cache
        fused_s3_paths = df_cache.get("fused_s3_paths", {})
        if not fused_s3_paths:
            return JSONResponse(
                status_code=400,
                content={"error": "No fused S3 paths available in cache. Please load data first."}
            )
        
        # Calculate center position from all annotations
        if annotations:
            avg_x = sum(a["point"][0] for a in annotations) / len(annotations)
            avg_y = sum(a["point"][1] for a in annotations) / len(annotations)
            avg_z = sum(a["point"][2] for a in annotations) / len(annotations)
            position = [avg_x, avg_y, avg_z, 0]
        else:
            position = None
        
        logger.info(f"Center position: {position}")
        
        # Create the neuroglancer link
        ng_link = ng_utils.create_link_with_multiple_annotations(
            fused_s3_paths=fused_s3_paths,
            annotations=annotations,
            position=position,
            layer_name=layer_name,
            annotation_color=annotation_color,
            spacing=3.0,
            cross_section_scale=cross_section_scale
        )
        
        logger.info(f"Successfully created Neuroglancer link with {len(annotations)} annotations")
        
        return {
            "url": ng_link,
            "annotation_count": len(annotations),
            "missing_spots": len(missing_spots),
            "layer_name": layer_name
        }
        
    except Exception as e:
        logger.error(f"Error creating multi-annotation neuroglancer link: {e}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to create neuroglancer link: {str(e)}"}
        )


@app.get("/api/datasets")
async def list_datasets():
    """List all available datasets in the local cache, including virtual tile datasets."""
    try:
        cache_path = S3_CACHE_BASE / S3_BUCKET
        datasets = []

        if cache_path.exists():
            for dataset_dir in cache_path.iterdir():
                if dataset_dir.is_dir() and not dataset_dir.name.startswith('.'):
                    # Get directory creation time
                    stat = dataset_dir.stat()
                    creation_time = datetime.fromtimestamp(stat.st_mtime)
                    
                    # Check if dataset has data - for virtual tile datasets, check for parquet file
                    parquet_file = dataset_dir / f"{dataset_dir.name}.parquet"
                    spots_dir = dataset_dir / "image_spot_spectral_unmixing"
                    
                    # Dataset has data if it has either the spots directory OR a parquet file
                    has_data = spots_dir.exists() or parquet_file.exists()
                    
                    datasets.append({
                        "name": dataset_dir.name,
                        "creation_date": creation_time.strftime("%Y-%m-%d %H:%M:%S"),
                        "has_data": has_data,
                        "is_current": DATA_PREFIX is not None and dataset_dir.name == DATA_PREFIX
                    })
        
        # Sort by creation date (newest first)
        datasets.sort(key=lambda x: x["creation_date"], reverse=True)
        
        return {"datasets": datasets}
    
    except Exception as e:
        logger.error(f"Error listing datasets: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/datasets/download")
async def download_dataset(request: Request):
    """Download a dataset from S3 to local cache. Detects tiled datasets and creates virtual entries."""
    try:
        data = await request.json()
        dataset_name = data.get("dataset_name")
        
        if not dataset_name:
            return JSONResponse(status_code=400, content={"error": "Dataset name is required"})
        
        # Check if this is already a virtual tile dataset (ends with _X_####_Y_####_Z_####)
        import re
        tile_pattern = re.compile(r'_X_\d+_Y_\d+_Z_\d+$')
        if tile_pattern.search(dataset_name):
            return JSONResponse(
                status_code=400,
                content={
                    "error": (
                        f"Cannot download virtual tile dataset '{dataset_name}'. "
                        "Please download the base dataset instead."
                    ),
                    "hint": (
                        "Remove the tile suffix "
                        "(e.g., '_X_0000_Y_0000_Z_0000') and try again."
                    )
                }
            )
        
        # Check if dataset exists on S3 by looking for the processing manifest
        manifest_key = find_processing_manifest(S3_BUCKET, dataset_name)
        
        if not manifest_key:
            return JSONResponse(
                status_code=404,
                content={
                    "error": "Dataset not found on S3 - processing_manifest.json not found",
                    "checked_paths": [
                        f"s3://{S3_BUCKET}/{dataset_name}/processing_manifest.json",
                        f"s3://{S3_BUCKET}/{dataset_name}/derived/processing_manifest.json"
                    ]
                }
            )
        
        logger.info(f"Found dataset manifest at: s3://{S3_BUCKET}/{manifest_key}")
        
        # Download the processing manifest first
        manifest_local_path = s3_handler.download_file(
            key=manifest_key,
            bucket_name=S3_BUCKET,
            use_cache=True
        )
        
        if manifest_local_path is None:
            return JSONResponse(status_code=500, content={"error": "Failed to download processing manifest"})
        
        downloaded_files = [str(manifest_local_path)]
        
        # Check for tile structure
        tile_folders = detect_tile_structure(S3_BUCKET, dataset_name)
        
        if tile_folders:
            # Tiled dataset - create virtual datasets for each tile
            logger.info(f"Detected {len(tile_folders)} tiles in dataset {dataset_name}")
            
            for tile_folder in tile_folders:
                tile_suffix = extract_tile_suffix(tile_folder)
                virtual_dataset_name = f"{dataset_name}_{tile_suffix}"
                spots_key = f"{dataset_name}/image_spot_spectral_unmixing/"
                
                logger.info(f"Creating virtual tile dataset: {virtual_dataset_name}")
                
                try:
                    # Load and merge this tile's data
                    merged_df = load_and_merge_spots_from_s3(
                        S3_BUCKET, dataset_name, spots_key, tile_folder=tile_folder,
                        cache_dir=str(S3_CACHE_BASE)
                    )
                    if merged_df is not None:
                        logger.info(f"Successfully created parquet for tile {virtual_dataset_name}")
                        parquet_path = (
                            S3_CACHE_BASE / S3_BUCKET / virtual_dataset_name /
                            f"{virtual_dataset_name}.parquet"
                        )
                        if parquet_path.exists():
                            downloaded_files.append(str(parquet_path))
                    else:
                        logger.warning(f"Could not create parquet for tile {virtual_dataset_name}")
                except Exception as e:
                    logger.error(f"Error processing tile {tile_folder}: {e}", exc_info=True)
            
            return {
                "success": True,
                "dataset_name": dataset_name,
                "is_tiled": True,
                "tile_count": len(tile_folders),
                "virtual_datasets": [f"{dataset_name}_{extract_tile_suffix(tf)}" for tf in tile_folders],
                "downloaded_files": downloaded_files
            }
        else:
            # Regular fused dataset - original behavior
            spots_key = f"{dataset_name}/image_spot_spectral_unmixing/"
            spots_file = find_unmixed_spots_file(S3_BUCKET, spots_key, "unmixed_spots_*.pkl")
            
            if not spots_file:
                return JSONResponse(
                    status_code=404,
                    content={
                        "error": "Spots data file not found",
                        "checked_path": f"s3://{S3_BUCKET}/{spots_key}unmixed_spots_*.pkl"}
                )
            
            # Create the merged parquet file
            try:
                merged_df = load_and_merge_spots_from_s3(S3_BUCKET, dataset_name, spots_key, cache_dir=str(S3_CACHE_BASE))
                if merged_df is not None:
                    logger.info(f"Successfully created merged parquet file for dataset {dataset_name}")
                else:
                    logger.warning(f"Could not create merged parquet file for dataset {dataset_name}")
            except Exception as e:
                logger.warning(f"Error creating merged parquet file: {e}")
            
            # Download related files (ratios and summary stats)
            related_files = find_related_files(S3_BUCKET, spots_key, spots_file)
            
            parquet_file = S3_CACHE_BASE / S3_BUCKET / dataset_name / f"{dataset_name}.parquet"
            if parquet_file.exists():
                downloaded_files.append(str(parquet_file))
            
            if related_files['ratios']:
                ratios_local_path = s3_handler.download_file(
                    key=related_files['ratios'],
                    bucket_name=S3_BUCKET,
                    use_cache=True
                )
                if ratios_local_path:
                    downloaded_files.append(str(ratios_local_path))
            
            if related_files['summary_stats']:
                stats_local_path = s3_handler.download_file(
                    key=related_files['summary_stats'],
                    bucket_name=S3_BUCKET,
                    use_cache=True
                )
                if stats_local_path:
                    downloaded_files.append(str(stats_local_path))
            
            return {
                "success": True,
                "dataset_name": dataset_name,
                "is_tiled": False,
                "downloaded_files": downloaded_files
            }
    
    except Exception as e:
        logger.error(f"Error downloading dataset: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/api/datasets/set-active")
async def set_active_dataset(request: Request):
    """Set the active dataset for the application."""
    try:
        data = await request.json()
        dataset_name = data.get("dataset_name")
        
        if not dataset_name:
            return JSONResponse(status_code=400, content={"error": "Dataset name is required"})
        
        # Verify the dataset exists locally
        cache_path = S3_CACHE_BASE / S3_BUCKET / dataset_name
        if not cache_path.exists():
            return JSONResponse(status_code=404, content={"error": "Dataset not found in local cache"})
        
        # Update the global variable
        global DATA_PREFIX
        DATA_PREFIX = dataset_name
        
        # Clear the cache to force reload with new dataset
        df_cache["data"] = None
        df_cache["last_loaded"] = None
        df_cache["target_key"] = None
        df_cache["processing_manifest"] = None
        df_cache["spot_channels_from_manifest"] = None
        df_cache["spot_details"] = None
        df_cache["fused_s3_paths"] = None
        df_cache["sankey_data"] = None
        
        logger.info(f"Active dataset changed to: {dataset_name}")
        
        return {
            "success": True,
            "dataset_name": dataset_name,
            "message": "Active dataset updated successfully"
        }
    
    except Exception as e:
        logger.error(f"Error setting active dataset: {e}", exc_info=True)
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/")
@app.get("/unmixed-spots")
async def unmixed_spots_page(request: Request):
    logger.info("Unmixed spots page accessed")
    return templates.TemplateResponse(request=request, name="unmixed_spots.html", context={"version": __version__})


def static_stamp(*names: str) -> str:
    """Build a cache-busting token from static files' modification times.

    StaticFiles sends an ETag but no Cache-Control, so browsers fall
    back to heuristic freshness and can serve a stale script without
    revalidating. Stamping the URL means an edited asset is always a
    different URL, and always loads.

    Args:
        *names: Paths relative to the static directory.

    Returns:
        A short hex token that changes whenever any named file does.
    """
    newest = 0.0
    for name in names:
        path = static_dir / name
        if path.exists():
            newest = max(newest, path.stat().st_mtime)
    return format(int(newest), "x")


@app.get("/bleedthrough")
async def bleedthrough_page(request: Request):
    """Serve the channel bleed-through diagnostics page."""
    logger.info("Bleedthrough page accessed")
    return templates.TemplateResponse(
        request=request,
        name="bleedthrough.html",
        context={
            "version": __version__,
            "asset_stamp": static_stamp(
                "js/bleedthrough.js", "js/pipeline_view.js", "js/colors.js",
                "css/styles.css",
            ),
        },
    )


@app.get("/api/bleedthrough/dataset-paths")
async def bleedthrough_dataset_paths():
    """Suggest OMEZarr dataset roots from datasets cached locally.

    Populates the dropdown beside the free-text path field so the long
    HCR_... prefixes do not have to be typed by hand. Suggests the
    dataset root rather than a fused subdirectory, because channel
    detection descends into whichever layout the dataset uses.
    """
    cache_path = S3_CACHE_BASE / S3_BUCKET
    suggestions = []
    if cache_path.exists():
        for entry in sorted(cache_path.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            suggestions.append(
                {
                    "dataset": entry.name,
                    "base_path": f"s3://{S3_BUCKET}/{entry.name}",
                }
            )
    return {"datasets": suggestions, "bucket": S3_BUCKET}


if __name__ == '__main__':
    # Get host and port from environment or config
    host = os.getenv('SEESPOT_HOST') or config.get('server', {}).get('host', '0.0.0.0')
    port = int(os.getenv('SEESPOT_PORT') or config.get('server', {}).get('port', 5555))
    uvicorn.run(app, host=host, port=port)
