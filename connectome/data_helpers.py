import os
import pandas as pd
import logging
from paths import PROJECT_ROOT


def add_coords(connections_df, coords_df):
    """Add pre and post neuron coordinates to connections dataframe"""

    # If coords' columns are based on soma, rename them
    if "soma_x" in coords_df.columns:
        coords_df = coords_df.rename(
            columns={
                "soma_x": "pos_x",
                "soma_y": "pos_y",
                "soma_z": "pos_z",
            }
        )

    # Make sure all root ids are strings
    coords_df["root_id"] = coords_df["root_id"].astype(str)
    connections_df["pre_root_id"] = connections_df["pre_root_id"].astype(str)
    connections_df["post_root_id"] = connections_df["post_root_id"].astype(str)
    
    # Add pre-neuron coordinates
    df = connections_df.merge(
        coords_df[["root_id", "pos_x", "pos_y", "pos_z"]],
        left_on="pre_root_id",
        right_on="root_id",
        how="left",
        suffixes=("", "_pre"),
    )
    
    # Remove unnecessary column
    if "root_id" in df.columns:
        df = df.drop("root_id", axis=1)
    
    # Add post-neuron coordinates
    df = df.merge(
        coords_df[["root_id", "pos_x", "pos_y", "pos_z"]],
        left_on="post_root_id",
        right_on="root_id",
        how="left",
        suffixes=("_pre", "_post"),
    )
    
    # Remove unnecessary column
    if "root_id" in df.columns:
        df = df.drop("root_id", axis=1)

    # Rename columns for clarity
    df = df.rename(
        columns={
            "pos_x_pre": "pre_x",
            "pos_y_pre": "pre_y",
            "pos_z_pre": "pre_z",
            "pos_x_post": "post_x",
            "pos_y_post": "post_y",
            "pos_z_post": "post_z",
        }
    )
    
    return df

def setup_logging(level: int = logging.INFO) -> None:
    """Configure global logging in a consistent way.

    If the root logger already has handlers attached, the function does
    nothing so it can be called safely from multiple modules.
    """
    if logging.getLogger().handlers:
        return  # logging already configured elsewhere

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_logger(name: str, debug: bool = False) -> logging.Logger:
    """Get a logger for a specific module.

    Args:
        name: Logger name (typically the module name).
        debug: If True, set the logger to DEBUG level; otherwise INFO.
    """
    level = logging.DEBUG if debug else logging.INFO
    setup_logging(level=level)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    return logger


def load_connections(file_name: str = "connections.csv", root_dir: str = PROJECT_ROOT) -> pd.DataFrame:
    """Load a connections CSV and aggregate duplicate rows.

    The function enforces the column dtypes used across the codebase and
    groups any repeated (pre, post) pairs by summing *syn_count*.
    """
    path = os.path.join(root_dir, "new_data", file_name)

    df = pd.read_csv(
        path,
        dtype={
            "pre_root_id": "string",
            "post_root_id": "string",
            "syn_count": "int32",
        },
    )

    # Aggregate duplicates just in case
    df = (
        df.groupby(["pre_root_id", "post_root_id"], as_index=False)
        .sum("syn_count")
        .sort_values(["pre_root_id", "post_root_id"])
    )
    return df


def load_neuron_coordinates(
    file_name: str = "neuron_annotations.tsv",
    root_dir: str = PROJECT_ROOT,
    nanometres: bool = True,
) -> pd.DataFrame:
    """Load the master neuron annotation table with cleaned coordinates.

    The table gives the coordinates in FlyWire voxels of 4 x 4 x 40 nm, so distances
    computed from them underweight the z axis tenfold. They are converted to nanometres
    unless ``nanometres=False``.
    """
    path = os.path.join(root_dir, "new_data", file_name)

    nc = pd.read_table(
        path,
        dtype={
            "root_id": "string",
            "soma_x": "float32",
            "soma_y": "float32",
            "soma_z": "float32",
            "cell_type": "string",
        },
        usecols=[
            "root_id",
            "pos_x",
            "pos_y",
            "pos_z",
            "soma_x",
            "soma_y",
            "soma_z",
            "cell_type",
        ],
    )

    # Prefer soma coordinates; fall back to centroid (pos_*) when missing
    nc["soma_x"] = nc["soma_x"].fillna(nc["pos_x"])
    nc["soma_y"] = nc["soma_y"].fillna(nc["pos_y"])
    nc["soma_z"] = nc["soma_z"].fillna(nc["pos_z"])

    nc = (
        nc.drop(columns=["pos_x", "pos_y", "pos_z"])
        .rename(columns={"soma_x": "pos_x", "soma_y": "pos_y", "soma_z": "pos_z"})
    )
    if nanometres:
        nc[["pos_x", "pos_y", "pos_z"]] *= [4, 4, 40]
    return nc


# Sweep / analysis helpers
def load_cell_type_lists(adult_dir: str = "adult_data") -> tuple[list[str], list[str]]:
    """Return (cell_types, rational_cell_types).

    Notes
    -----
    The function is resilient to missing files: when the expected CSVs are not
    found it returns empty lists so that upstream code can decide whether to
    skip cell-type–specific logic.
    """

    ct_path = os.path.join(adult_dir, "cell_types.csv")
    rat_path = os.path.join(adult_dir, "rational_cell_types.csv")

    if not (os.path.exists(ct_path) and os.path.exists(rat_path)):
        return [], []

    cts_df = pd.read_csv(ct_path)
    cts_df = cts_df[cts_df["count"] > 1000]
    rational = pd.read_csv(rat_path, index_col=0).index.tolist()
    forbidden = rational + ["R8", "R7", "R1-6"]
    cell_types = [x for x in cts_df["cell_type"].values if x not in forbidden]
    return cell_types, rational
