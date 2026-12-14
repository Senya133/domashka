import sys
import subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "numpy", "scipy", "matplotlib"])
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator
from scipy.constants import c
from scipy.special import spherical_jn, spherical_yn


class ParametersReader:
    """Читает параметры указанного варианта из входного XML."""

    def read(self, path: Path, variant: int) -> tuple[float, float, float]:
        root = ET.parse(path).getroot()
        entry = root.find(f"variant[@number='{variant}']")
        if entry is None:
            raise ValueError(f"Вариант {variant} отсутствует в {path.name}.")

        diameter = float(entry.attrib["D"])
        fmin = float(entry.attrib["fmin"])
        fmax = float(entry.attrib["fmax"])
        if not (math.isfinite(diameter) and diameter > 0):
            raise ValueError("Диаметр должен быть положительным и конечным.")
        if not (0 < fmin < fmax < math.inf):
            raise ValueError("Требуются частоты 0 < fmin < fmax < ∞.")
        return diameter, fmin, fmax


class SphereRcsCalculator:
    """Вычисляет ЭПР сферы по формулам (1)–(4) задания."""

    def calculate(
        self, frequency: np.ndarray, diameter: float, terms: int = 24
    ) -> tuple[np.ndarray, np.ndarray]:
        wavelength = c / frequency
        x = (2 * np.pi / wavelength) * (diameter / 2)
        amplitude = np.zeros_like(wavelength, dtype=complex)

        j_previous = spherical_jn(0, x)
        h_previous = j_previous + 1j * spherical_yn(0, x)
        for n in range(1, terms + 1):
            j = spherical_jn(n, x)
            h = j + 1j * spherical_yn(n, x)
            a = j / h
            b = (x * j_previous - n * j) / (x * h_previous - n * h)
            amplitude += (-1)**n * (n + 0.5) * (b - a)
            j_previous, h_previous = j, h

        rcs = (wavelength**2 / np.pi) * np.abs(amplitude)**2
        return wavelength, rcs


class XmlResultWriter:
    """Сохраняет три ряда значений в XML формата № 5."""

    def write(
        self, path: Path, frequency: np.ndarray, wavelength: np.ndarray,
        rcs: np.ndarray,
    ) -> None:
        root = ET.Element("data")
        for group, tag, values in (
            ("frequencydata", "f", frequency),
            ("lambdadata", "lambda", wavelength),
            ("rcsdata", "rcs", rcs),
        ):
            series = ET.SubElement(root, group)
            for value in values:
                ET.SubElement(series, tag).text = format(value, ".16g")

        ET.indent(root, space="    ")
        with path.open("wb") as file:
            file.write(b'<?xml version="1.1" encoding="UTF-8" ?>\n')
            ET.ElementTree(root).write(file, encoding="utf-8")
            file.write(b"\n")


class RcsPlotter:
    """Строит линейный график зависимости ЭПР от частоты."""

    def save(self, path: Path, frequency: np.ndarray, rcs: np.ndarray) -> None:
        figure = Figure(figsize=(8, 4.7), layout="constrained")
        ax = figure.subplots()
        frequency_ghz = frequency / 1e9
        ax.plot(frequency_ghz, rcs, color="#16558a", linewidth=1.8)
        ax.set_title("ЭПР идеально проводящей сферы", pad=12)
        ax.set_xlabel("Частота, ГГц")
        ax.set_ylabel("ЭПР, м²")
        ax.set_xlim(0, frequency_ghz[-1])
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.grid(color="#dce4ec", linewidth=0.7)
        ax.set_axisbelow(True)
        figure.savefig(path, dpi=220)


def main() -> None:
    directory = Path(__file__).resolve().parent
    diameter, fmin, fmax = ParametersReader().read(
        directory / "task_rcs_01.xml", variant=3
    )
    frequency = np.linspace(fmin, fmax, num=2500)
    wavelength, rcs = SphereRcsCalculator().calculate(frequency, diameter)
    RcsPlotter().save(directory / "rcs_plot.png", frequency, rcs)
    XmlResultWriter().write(
        directory / "rcs_result.xml", frequency, wavelength, rcs
    )


if __name__ == "__main__":
    main()
