"""Writes a made-up Agilent OpenLab result set (.rslt folder) in the instrument's file layout.

Nothing here comes from a real run: the chromatogram is a rising baseline with a ripple and Gaussian peaks,
and the mass spectra are the ions given for each compound over a constant background. The files are laid
out as OpenLab CDS 2 writes them (see ``reactionnmr.adapters.openlab``), so the reader is tested on the same
bytes it meets on an instrument.
"""
from __future__ import annotations

import struct
import zipfile
from pathlib import Path

import numpy as np

ARRAY_SCALE = 1000 / 2 ** 27     # the diode-array scale factor a result set states
RECORD = "<iiidhidddhfdd" + "hqiidddd"
SCHEMA = """<?xml version="1.0" encoding="utf-8"?>
<xs:schema xmlns:xs="http://www.w3.org/2001/XMLSchema" version="2.1">
<xs:complexType name="ScanRecordType"><xs:sequence>
<xs:element name="ScanID" type="xs:int" /><xs:element name="ScanMethodID" type="xs:int" />
<xs:element name="TimeSegmentID" type="xs:int" /><xs:element name="ScanTime" type="xs:double" />
<xs:element name="MSLevel" type="xs:short" /><xs:element name="ScanType" type="xs:int" />
<xs:element name="TIC" type="xs:double" /><xs:element name="BasePeakMZ" type="xs:double" />
<xs:element name="BasePeakValue" type="xs:double" /><xs:element name="IonPolarity" type="xs:short" minOccurs="0" />
<xs:element name="Fragmentor" type="xs:float" minOccurs="0" />
<xs:element name="MeasuredMassRangeMin" type="xs:double" minOccurs="0" />
<xs:element name="MeasuredMassRangeMax" type="xs:double" minOccurs="0" />
<xs:element name="SpectrumParamValues" type="SpectrumParamsType" maxOccurs="unbounded" />
<xs:element name="Padding" minOccurs="0"><xs:complexType><xs:sequence>
<xs:element name="PadBytes" type="xs:byte" minOccurs="0" maxOccurs="unbounded" /></xs:sequence></xs:complexType></xs:element>
</xs:sequence></xs:complexType>
<xs:complexType name="SpectrumParamsType"><xs:sequence>
<xs:element name="SpectrumFormatID" type="xs:short" /><xs:element name="SpectrumOffset" type="xs:long" />
<xs:element name="ByteCount" type="xs:int" /><xs:element name="PointCount" type="xs:int" />
<xs:element name="MinX" type="xs:double" /><xs:element name="MaxX" type="xs:double" />
<xs:element name="MinY" type="xs:double" /><xs:element name="MaxY" type="xs:double" />
</xs:sequence></xs:complexType></xs:schema>"""


def _text(value, wide=True):
    """A length byte and the characters, two bytes each when ``wide``."""
    return bytes([len(value)]) + (value.encode("utf-16-le") if wide else value.encode("ascii"))


def _channel(time_min, signal, description, unit="mAU"):
    """One single-wavelength signal in the instrument's channel layout: doubles after a fixed header."""
    head = bytearray(0x1800)
    head[0:4] = _text("179", wide=False)
    head[0x11A:0x122] = struct.pack(">ff", time_min[0] * 60000, time_min[-1] * 60000)
    head[0x127C:0x1284] = struct.pack(">d", 1.)
    for offset, value in ((0x104C, unit), (0x1075, description)):
        head[offset:offset + 1 + 2 * len(value)] = _text(value)
    return bytes(head) + np.asarray(signal, "<f8").tobytes()


def _array(time_min, wavelengths, data):
    """The diode-array spectra: per time a 22-byte header (time, wavelength range) and one double per wavelength."""
    head = bytearray(0x1000)
    head[0:4] = _text("131", wide=False)
    head[347:347 + 5] = _text("OL")
    head[0x116:0x11A] = struct.pack(">I", len(time_min))
    head[0xC0D:0xC15] = struct.pack(">d", 1.)
    step = wavelengths[1] - wavelengths[0]
    body = b"".join(struct.pack("<IIHHH8x", 0, int(round(t * 60000)), int(wavelengths[0] * 20), int(wavelengths[-1] * 20), int(step * 20))
                    + np.asarray(row / ARRAY_SCALE, "<f8").tobytes()     # stored in units of the stated scale factor
                    for t, row in zip(time_min, data))
    return bytes(head) + body


def gaussian(time, centre, width):
    return np.exp(-((time - centre) / width) ** 2 / 2)


def write(folder: Path, name="made-up", compounds=(), *, delay_min=.016, ripple=.3, minutes=6., seed=0,
          vendor_peaks=(), polarities=("+", "-"), stated_delay=True, injections=1, samples=(), gradient_back_min=None,
          jitter=True) -> Path:
    """Write ``<folder>/<name>.rslt`` and return it.

    ``compounds`` are dicts with ``rt`` (min at the UV detector), ``uv`` (peak height in mAU at 254 nm; 0 for a
    compound that does not absorb), optional ``uv_210``, ``uv_max`` (where its band in the array spectra is highest,
    254 nm unless given) and ``ions``: {"+": {m/z: height}, "-": {...}}. The mass
    spectrometer sees each compound ``delay_min`` later. ``vendor_peaks`` are (signal name, retention time,
    area, area %, height) rows for the vendor's own table. ``gradient_back_min`` writes an acquisition method
    whose pump programme steps back to its starting mix at that time. With ``jitter`` an ion's m/z scatters by 0.1 from scan to scan, as on the instrument.
    ``samples`` makes the result set a sequence's: one (sample name, sample type, vial) per injection, written to each
    injection's own file and to the listing, one ``InjectionMetaData`` each, as the acquisition software does.
    """
    rng = np.random.default_rng(seed)
    result_set = Path(folder) / f"{name}.rslt"
    result_set.mkdir(parents=True)
    time = np.arange(1, int(minutes * 600) + 1) / 600.          # ten points a second, as the instrument writes
    drift = 40 * np.clip(time - .8, 0, None) / minutes + ripple * np.sin(2 * np.pi * time / .043)
    signals = {"DAD1E": ("DAD1E,Sig=254,4  Ref=360,100", "uv", .1), "DAD1B": ("DAD1B,Sig=210,4  Ref=360,100", "uv_210", 1.)}
    traces = {}
    for code, (description, key, baseline_share) in signals.items():
        trace = baseline_share * drift + rng.normal(0, .003, len(time))
        for compound in compounds:
            trace = trace + compound.get(key, compound.get("uv", 0.)) * gaussian(time, compound["rt"], .014)
        traces[code] = (description, trace)
    wavelengths = np.arange(190., 401., 1.)
    spectra = np.outer(.1 * drift, np.exp(-(wavelengths - 190) / 60))
    for compound in compounds:   # one absorption band about ``uv_max``, as high at 254 nm as the compound's 254 nm channel
        band = gaussian(wavelengths, compound.get("uv_max", 254.), 30.)
        spectra += np.outer(compound.get("uv", 0.) * gaussian(time, compound["rt"], .014), band / band[wavelengths == 254.])

    # mass spectra: the modes alternate scan by scan
    cycle, records, stored = .92 / 60 / max(1, len(polarities)), [], bytearray(68)
    for number in range(int(minutes / cycle) if polarities else 0):
        sign = polarities[number % len(polarities)]
        when = (number + 1) * cycle
        mz = np.round(rng.choice(np.arange(1010, 9990), size=40, replace=False) / 10, 1)   # a thin constant background
        heights = rng.poisson(300, len(mz)).astype(float)
        for compound in compounds:
            for ion, height in compound.get("ions", {}).get(sign, {}).items():
                seen = height * gaussian(when, compound["rt"] + delay_min, .016)
                if seen > 50:
                    mz = np.append(mz, round(ion + (rng.choice([-.1, 0., 0., .1]) if jitter else 0.), 1))
                    heights = np.append(heights, seen)
        order = np.argsort(mz)
        mz, heights = mz[order], heights[order]
        records.append(struct.pack(RECORD, number + 1, 1 + polarities.index(sign), 1, when, 1, 1, heights.sum(), mz[heights.argmax()],
                                   heights.max(), {"+": 0, "-": 1}[sign], 130. if sign == "+" else -130., 100., 1000.,
                                   1, len(stored), 16 * len(mz), len(mz), mz.min(), mz.max(), 0., heights.max()))
        stored += mz.astype("<f8").tobytes() + heights.astype("<f8").tobytes()
    header = bytearray(296)
    header[0x58:0x5C] = struct.pack("<I", 296)

    ids = {code: f"0000000{index}-0000-4000-8000-00000000000{index}" for index, code in enumerate([*signals, "DAD1I", "SQ1A"], 1)}
    manifest = ['<?xml version="1.0" encoding="utf-8"?><ACMD xmlns="urn:schemas-agilent-com:acmd20"><InjectionInfo>'
                f"<SampleName>{name}</SampleName><RunDateTime>2026-01-01T12:00:00</RunDateTime><InjectionVolume>2</InjectionVolume>"
                "<InjectionVolumeUnits>µL</InjectionVolumeUnits><AcquisitionMethod>C:\\Methods\\Made-up gradient.amx</AcquisitionMethod>"
                "</InjectionInfo><Signals>"]
    for code, (description, _) in traces.items():
        manifest.append(f"<Signal><Encoding>Agilent.OpenLab.Rawdata/Signal179</Encoding><TraceId>{ids[code]}</TraceId><DeviceName>DAD</DeviceName>"
                        f"<Description>{description}</Description><ScaleFactor>0</ScaleFactor><Units>mAU</Units></Signal>")
    manifest.append(f"<Signal><Encoding>Agilent.OpenLab.Rawdata/Spectra131</Encoding><TraceId>{ids['DAD1I']}</TraceId><DeviceName>DAD</DeviceName>"
                    f"<Description>DAD1I,DAD: Spectrum</Description><ScaleFactor>{ARRAY_SCALE!r}</ScaleFactor><Units>mAU</Units></Signal></Signals></ACMD>")
    for injection in range(len(samples) or injections):
        stem = result_set / f"2026-01-01 12-00-0{injection}-01"
        sample = samples[injection][0] if samples else name
        with zipfile.ZipFile(stem.with_suffix(".dx"), "w") as archive:
            archive.writestr("injection.acmd", "".join(manifest).replace(f"<SampleName>{name}<", f"<SampleName>{sample}<"))
            archive.writestr("MSData/MSScan.xsd", SCHEMA)
            archive.writestr("MSData/Devices.xml", "<Devices><Device DeviceID=\"1\"><ModelNumber>Made-up MSD</ModelNumber></Device></Devices>")
            for code, (description, trace) in traces.items():
                archive.writestr(f"{ids[code]}.CH", _channel(time, trace, description))
            archive.writestr(f"{ids['DAD1I']}.UV", _array(time, wavelengths, spectra))
        if polarities:
            Path(str(stem) + ".MSScan.bin").write_bytes(bytes(header) + b"".join(records))
            Path(str(stem) + ".MSPeak.bin").write_bytes(bytes(stored))
        rows = "".join(f'<SignalResult><Signal_ID id="{signal}" /><Peak><RetentionTime val="{rt}" unit="min" /><Type>NormalPeak</Type>'
                       f'<Area val="{area}" /><AreaPercent val="{percent}" /><Height val="{height}" /><BeginTime val="{rt - .05}" />'
                       f'<EndTime val="{rt + .05}" /><BaselineCode>BB</BaselineCode><BaselineRetentionHeight val="0" /></Peak></SignalResult>'
                       for signal, rt, area, percent, height in vendor_peaks)
        with zipfile.ZipFile(stem.with_suffix(".rx"), "w") as archive:
            archive.writestr("Base/InjectionACAML", '<ACAML xmlns="urn:schemas-agilent-com:acaml21"><Doc><Content><Injections><Result>' + rows
                             + "<DataAnalysisSoftware>Made-up data analysis 1.0</DataAnalysisSoftware></Result></Injections></Content></Doc></ACAML>")
    if gradient_back_min is not None:
        steps = "".join(f'<TimetableEntry xsi:type="ChangeSolventCompositionType"><Time>{when}</Time><PercentA>{100 - b}</PercentA>'
                        f"<PercentB>{b}</PercentB><PercentC>0</PercentC><PercentD>0</PercentD></TimetableEntry>"
                        for when, b in ((.5, 5), (gradient_back_min - .6, 95), (gradient_back_min - .1, 95), (gradient_back_min, 5)))
        with zipfile.ZipFile(result_set / "Made-up gradient.amx", "w") as archive:
            archive.writestr("DeviceMethodSettings/AgilentPumpDriver%231", f"<PumpMethod><Timetable>{steps}</Timetable></PumpMethod>")
    listed = "".join(f'<Signal id="{code}"><Name>{code}</Name><Type>Chromatogram</Type><TimeShift val="0" unit="min" /></Signal>' for code in signals)
    shift = f'<TimeShift val="{-delay_min}" unit="min" />' if stated_delay else ""
    sequence = "".join(f'<InjectionMetaData RawDataFileName="2026-01-01 12-00-0{injection}-01.dx" SampleName="{sample}" SampleType="{kind}" '
                       f'VialNumber="{vial}" InjectionAcqDateTime="2026-01-01T12:0{injection}:00Z" />'
                       for injection, (sample, kind, vial) in enumerate(samples))
    (result_set / f"{name}.acaml").write_text(
        '<ACAML xmlns="urn:schemas-agilent-com:acaml21"><Doc><Content><Injections><MeasData>' + listed
        + f'<Signal id="SQ1A"><Name>SQ1A</Name><Type>Spectra</Type>{shift}</Signal></MeasData></Injections>'
        + (f"<ArrayOfInjectionMetaData>{sequence}</ArrayOfInjectionMetaData>" if samples else "") + "</Content></Doc></ACAML>",
        encoding="utf-8")
    return result_set
