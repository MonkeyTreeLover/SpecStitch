"""
read_spectrum.py
=====

Input/output functions for SpecStitch.

This module provides functions to load astronomical spectra from
different file formats and convert them into a  data structure.

Supported formats
-----------------
- TXT, DAT, ASCII
- CSV
- ECSV
- FITS binary tables
- One-dimensional FITS images with spectral WCS information
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.io import ascii, fits
from astropy.table import Table
from astropy.wcs import WCS
from specstitch.spectrum_dataclass import Spectrum

# ============================================================
# Column identification
# ============================================================

WAVELENGTH_NAMES = ["wavelength", "wave", "lambda", "lam", "wl", "spectral_axis"]

FLUX_NAMES = ["flux", "flam", "f_lambda", "intensity", "spectrum"]

UNCERTAINTY_NAMES = [
    "uncertainty",
    "error",
    "err",
    "sigma",
    "flux_error",
    "flux_err",
    "flux_uncertainty",
]


def _find_column(
    table: Table, candidates: Sequence[str], user_column: str | None = None
) -> str | None:
    """
    Identify a column in an Astropy table.

    The function first checks whether a column name was explicitly
    provided. Otherwise, it searches for common column names.

    Parameters
    ----------
    table
        Table containing the spectral data.
    candidates
        List of possible column names.
    user_column
        Explicitly specified column name. If None, the function
        searches using the candidate names.

    :return: Name of the identified column, or None if no column
        was found.
    """

    if user_column is not None:
        if user_column not in table.colnames:
            raise ValueError(
                f"Column '{user_column}' not found. Available columns: {table.colnames}"
            )
        return user_column

    columns = {name.lower(): name for name in table.colnames}

    for candidate in candidates:
        if candidate.lower() in columns:
            return columns[candidate.lower()]

    return None


# ============================================================
# Unit handling
# ============================================================


def _to_quantity(values: Any, default_unit: u.UnitBase | None = None) -> u.Quantity:
    """
    Convert input values into an Astropy Quantity.

    Existing units are preserved. If the input has no unit,
    the specified default unit is applied.

    Parameters
    ----------
    values
        Input array or Astropy table column.
    default_unit
        Unit to apply if the input does not contain a unit.

    :return: Input values as an Astropy Quantity.
    """

    existing_unit = getattr(values, "unit", None)

    if existing_unit is not None:
        return u.Quantity(values)

    if default_unit is not None:
        return u.Quantity(values, unit=default_unit)

    return u.Quantity(values)


# ============================================================
# Table reader
# ============================================================


def _read_table(
    path: Path,
    format: str | None = None,
    hdu: int | str | None = None,
    wavelength_col: str | None = None,
    flux_col: str | None = None,
    uncertainty_col: str | None = None,
) -> tuple[Any, Any, Any | None, dict]:
    """
    Read a spectrum stored as a table.

    Supports ASCII, CSV, ECSV, and FITS tables.

    Parameters
    ----------
    path
        Path to the input file.
    format
        Astropy table format. If None, the format is inferred
        from the file extension or detected automatically.
    hdu
        FITS extension to read. Only relevant for FITS files.
    wavelength_col
        Name of the wavelength column.
    flux_col
        Name of the flux column.
    uncertainty_col
        Name of the uncertainty column.

    :return: Tuple containing wavelength, flux, uncertainty,
        and metadata.
    """

    suffix = path.suffix.lower()

    if format is None:
        if suffix == ".ecsv":
            format = "ascii.ecsv"
        elif suffix == ".csv":
            format = "ascii.csv"

    if suffix in [".fits", ".fit", ".fts"]:
        table = Table.read(path, format="fits", hdu=hdu)
    else:
        table = ascii.read(path, format=format)

    wave_name = _find_column(table, WAVELENGTH_NAMES, wavelength_col)

    flux_name = _find_column(table, FLUX_NAMES, flux_col)

    error_name = _find_column(table, UNCERTAINTY_NAMES, uncertainty_col)

    if wave_name is None or flux_name is None:
        raise ValueError(
            "Could not identify wavelength and flux columns. "
            f"Available columns: {table.colnames}. "
            "Specify wavelength_col and flux_col manually."
        )

    wavelength = table[wave_name]
    flux = table[flux_name]

    uncertainty = table[error_name] if error_name is not None else None

    return wavelength, flux, uncertainty, dict(table.meta)


# ============================================================
# FITS image reader
# ============================================================


def _read_fits_image(
    path: Path, hdu: int | str | None = None
) -> tuple[u.Quantity, u.Quantity, None, dict]:
    """
    Read a one-dimensional FITS image.

    The wavelength array is reconstructed from the spectral WCS
    information stored in the FITS header.

    Parameters
    ----------
    path
        Path to the FITS file.
    hdu
        FITS extension to read. If None, the first one-dimensional
        image HDU is selected.

    :return: Tuple containing wavelength, flux, None for uncertainty,
        and the FITS header as metadata.

    :raises ValueError: If no suitable one-dimensional FITS image
        or spectral WCS information is available.
    """

    with fits.open(path) as hdul:
        if hdu is not None:
            selected_hdu = hdul[hdu]

        else:
            selected_hdu = None

            for candidate in hdul:
                if candidate.data is not None and np.ndim(candidate.data) == 1:
                    selected_hdu = candidate
                    break

            if selected_hdu is None:
                raise ValueError("No one-dimensional FITS image found.")

        data = np.asarray(selected_hdu.data, dtype=float)

        header = selected_hdu.header.copy()

    if data.ndim != 1:
        raise ValueError("Only one-dimensional FITS images are supported.")

    spectral_wcs = WCS(header).sub(["spectral"])

    pixels = np.arange(len(data))
    wavelength_values = spectral_wcs.pixel_to_world_values(pixels)

    if isinstance(wavelength_values, tuple):
        wavelength_values = wavelength_values[0]

    wavelength_unit = spectral_wcs.world_axis_units[0]

    if not wavelength_unit:
        raise ValueError("No spectral wavelength unit found in FITS WCS.")

    wavelength = wavelength_values * u.Unit(wavelength_unit)

    flux_unit = header.get("BUNIT")

    if flux_unit:
        flux = data * u.Unit(flux_unit)
    else:
        flux = data * u.dimensionless_unscaled

    metadata = dict(header)

    return wavelength, flux, None, metadata


# ============================================================
# Data cleaning
# ============================================================


def _clean_spectrum(
    wavelength: u.Quantity, flux: u.Quantity, uncertainty: u.Quantity | None = None
) -> tuple[u.Quantity, u.Quantity, u.Quantity | None]:
    """
    Remove invalid data points and sort the spectrum by wavelength.

    Invalid wavelength and flux values are removed. Invalid
    uncertainty values are replaced with NaN, while the
    corresponding spectral data points are retained.

    Parameters
    ----------
    wavelength
        Wavelength array.
    flux
        Flux array.
    uncertainty
        Optional uncertainty array.

    :return: Cleaned wavelength, flux, and uncertainty arrays.
    """

    wavelength = u.Quantity(wavelength)
    flux = u.Quantity(flux)

    valid = np.isfinite(wavelength.value) & np.isfinite(flux.value)

    wavelength = wavelength[valid]
    flux = flux[valid]

    if uncertainty is not None:
        uncertainty = u.Quantity(uncertainty)[valid]

        error_values = uncertainty.value.copy()

        invalid_errors = ~np.isfinite(error_values) | (error_values <= 0)

        error_values[invalid_errors] = np.nan

        uncertainty = error_values * uncertainty.unit

    order = np.argsort(wavelength.value)

    wavelength = wavelength[order]
    flux = flux[order]

    if uncertainty is not None:
        uncertainty = uncertainty[order]

    if len(wavelength) == 0:
        raise ValueError("No valid data points found.")

    return wavelength, flux, uncertainty


# ============================================================
# Main loading function
# ============================================================


def load_spectrum(
    filename: str | Path,
    format: str | None = None,
    hdu: int | str | None = None,
    wavelength_col: str | None = None,
    flux_col: str | None = None,
    uncertainty_col: str | None = None,
    wavelength_unit: u.UnitBase = u.AA,
    flux_unit: u.UnitBase | None = None,
) -> Spectrum:
    """
    Load an astronomical spectrum from a supported file format.

    The function automatically detects the file format, identifies
    wavelength, flux, and uncertainty columns, and converts the
    data into a standardized Spectrum object.

    Supported formats include TXT, DAT, ASCII, CSV, ECSV,
    FITS tables, and one-dimensional FITS images.

    Parameters
    ----------
    filename
        Path to the spectrum file.
    format
        Optional Astropy table format, e.g. 'ascii.csv'.
    hdu
        FITS extension to read.
    wavelength_col
        Name of the wavelength column. If None, common column
        names are searched automatically.
    flux_col
        Name of the flux column. If None, common column names
        are searched automatically.
    uncertainty_col
        Name of the uncertainty column. If None, common column
        names are searched automatically.
    wavelength_unit
        Default wavelength unit if no unit is stored in the file.
        Defaults to Angstrom.
    flux_unit
        Default flux unit if no unit is stored in the file.
        If None, the flux is treated as dimensionless.

    :return: Spectrum object containing the loaded spectral data.

    :raises FileNotFoundError: If the specified file does not exist.
    :raises ValueError: If the file cannot be interpreted as a
        supported spectrum.
    """

    path = Path(filename)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    suffix = path.suffix.lower()

    if suffix in [".fits", ".fit", ".fts"]:
        # Try reading the file as a FITS table first.
        try:
            wavelength, flux, uncertainty, metadata = _read_table(
                path,
                format=format,
                hdu=hdu,
                wavelength_col=wavelength_col,
                flux_col=flux_col,
                uncertainty_col=uncertainty_col,
            )

        except (ValueError, TypeError, KeyError, IndexError):
            # If it is not a suitable table, try a FITS image.
            wavelength, flux, uncertainty, metadata = _read_fits_image(path, hdu=hdu)

    else:
        wavelength, flux, uncertainty, metadata = _read_table(
            path,
            format=format,
            wavelength_col=wavelength_col,
            flux_col=flux_col,
            uncertainty_col=uncertainty_col,
        )

    # Apply default units if the file does not contain units.
    wavelength = _to_quantity(wavelength, wavelength_unit)

    flux = _to_quantity(flux, flux_unit)

    if uncertainty is not None:
        uncertainty = _to_quantity(uncertainty, flux.unit)

    # Remove invalid data and sort by wavelength.
    wavelength, flux, uncertainty = _clean_spectrum(wavelength, flux, uncertainty)

    metadata["filename"] = str(path)

    return Spectrum(
        wavelength=wavelength, flux=flux, uncertainty=uncertainty, metadata=metadata
    )
