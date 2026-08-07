"""Browser-independent support for the local Streamlit research interface."""

from echostream.app.dashboard import (
    DashboardExportBundle,
    DashboardMesh,
    DashboardModels,
    DashboardSession,
    DeterministicMockPredictor,
    build_dashboard_exports,
    build_dashboard_frames,
    discover_processed_cases,
    prepare_mask_mesh,
    serialize_nifti_gz,
    validate_dashboard_paths,
)

__all__ = [
    "DashboardExportBundle",
    "DashboardMesh",
    "DashboardModels",
    "DashboardSession",
    "DeterministicMockPredictor",
    "build_dashboard_exports",
    "build_dashboard_frames",
    "discover_processed_cases",
    "prepare_mask_mesh",
    "serialize_nifti_gz",
    "validate_dashboard_paths",
]
