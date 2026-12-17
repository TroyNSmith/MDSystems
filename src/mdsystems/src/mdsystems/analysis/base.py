"""Base class for MDA analyses."""

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..utils import DiscSelector


class AnalysisBaseMDA(ABC):
    """Abstract base class for MDAnalysis analyses."""

    def __init__(self, out_dir: Path, resname: str):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.resname = resname

    @property
    @abstractmethod
    def file_suffix(self) -> str:
        """Suffix for output files, e.g. "msd_com_all" or "spatial_density"."""
        pass

    @property
    def filename(self) -> Path:
        """Construct the full output file path."""
        if self.selector is not None and self.selector.bins is not None:
            prefix = f"{type(self.selector).__name__}_"
        else:
            prefix = ""

        return self.out_dir / f"{prefix}{self.resname}_{self.file_suffix}.csv"

    def _generate_header(self, metadata: dict[str, Any] | None = None) -> list[str]:
        """Generate column headers for the output CSV file."""
        lines = [
            f"# Analysis Type: {self.__class__.__name__}",
            f"# Analysis Date: {datetime.now()}",
        ]

        if metadata:
            for key, value in metadata.items():
                lines.append(f"# {key}: {value}")

        return "\n".join(lines) + "\n"

    @abstractmethod
    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Method for running the analysis. Must be implemented by subclasses."""
        pass

    @abstractmethod
    def _plot_data(self, data: pd.DataFrame) -> None:
        """Plot the results. Must be implemented by subclasses."""
        pass

    def _save_data(self) -> None:
        """Save the results to a CSV file with a header."""
        header = self._generate_header(self.metadata)
        with open(self.filename, "w") as f:
            f.write(header)
            self.data.to_csv(f, index=False)

    def run(
        self,
        *,
        selector: DiscSelector | None = None,
        overwrite: bool = False,
        plot: bool = True,
    ) -> None:
        """Run the analysis, save results, and optionally plot."""
        self.selector = selector

        if not overwrite and self.filename.exists():
            print(f"[INFO] File {self.filename} already exists. Loading cached data.")
            self.data = pd.read_csv(self.filename, comment="#")
            return

        print(f"[INFO] Running {self.file_suffix.replace('_', ' ')}.")

        self.data, self.metadata = self._run_analysis()

        self._save_data()

        if plot:
            self._plot_data(self.data)
