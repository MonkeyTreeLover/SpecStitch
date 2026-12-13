"""
spectrum_dataclass.py
=====

Input/output functions for SpecStitch.

This module provides the `Spectrum`
dataclass for handling astronomical spectral data,
"""

from dataclasses import dataclass, field
from pathlib import Path

import astropy.units as u
from astropy.table import Table


@dataclass
class Spectrum:
    """
    Container for astronomical spectral data.

    The class stores wavelength, flux, optional uncertainties,
    and additional metadata.

    Parameters
    ----------
    wavelength
        Wavelength values, preferably with physical units.
    flux
        Flux values, preferably with physical units.
    uncertainty
        Optional flux uncertainties.
    metadata
        Additional information about the observation or file.

    Attributes
    ----------
    wavelength
        Wavelength array.
    flux
        Flux array.
    uncertainty
        Flux uncertainty array, if available.
    metadata
        Dictionary containing additional metadata.
    size
        Number of spectral data points.
    """

    wavelength: u.Quantity
    flux: u.Quantity
    uncertainty: u.Quantity | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Validate the input arrays after initialization.

        Ensures that wavelength, flux, and uncertainty arrays
        have compatible lengths.
        """

        self.wavelength = u.Quantity(self.wavelength)
        self.flux = u.Quantity(self.flux)

        if self.uncertainty is not None:
            self.uncertainty = u.Quantity(self.uncertainty)

        if len(self.wavelength) != len(self.flux):
            raise ValueError("Wavelength and flux must have the same length.")

        if self.uncertainty is not None and len(self.uncertainty) != len(self.flux):
            raise ValueError("Uncertainty and flux must have the same length.")

    @property
    def size(self) -> int:
        """
        Return the number of spectral data points.

        :return: Number of data points.
        """

        return len(self.wavelength)

    def save(
        self, filename: str | Path, format: str | None = None, overwrite: bool = False
    ) -> None:
        """
        Save the spectrum to a FITS or CSV file.

        The wavelength, flux, and optional uncertainty arrays
        are stored together with their units.

        Parameters
        ----------
        filename
            Output file path.
        format
            Output format ('fits' or 'csv'). If None, the format
            is inferred from the file extension.
        overwrite
            Whether an existing file should be overwritten.

        :raises ValueError: If an unsupported format is specified.
        :raises FileExistsError: If the output file already exists
            and overwrite is False.
        """

        path = Path(filename)

        if format is None:
            format = path.suffix.lower().lstrip(".")

        format = format.lower()

        if format in ["fit", "fts"]:
            format = "fits"

        if format not in ["fits", "csv"]:
            raise ValueError("Unsupported format. Choose 'fits' or 'csv'.")

        if path.exists() and not overwrite:
            raise FileExistsError(f"File already exists: {path}")

        table = Table()

        table["wavelength"] = self.wavelength
        table["flux"] = self.flux

        if self.uncertainty is not None:
            table["uncertainty"] = self.uncertainty

        table.meta.update(self.metadata)

        if format == "fits":
            table.write(path, format="fits", overwrite=overwrite)

        elif format == "csv":
            table.write(path, format="ascii.csv", overwrite=overwrite)
