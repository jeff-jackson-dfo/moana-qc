import datetime
import logging
from typing import ClassVar

import numpy as np
import pandas as pd
import xarray as xr

from ops_qc.utils import load_yaml

COMMON_METADATA_COLUMNS = {
    "gear_class": "Gear Class",
    "vessel_email": "Contact email",
    "vessel_name": "Vessel name",
    "email_status": "Email Status",
    "email_frequency": "Email Frequency",
    "expected_deck_unit_serial_number": "Deck unit serial number",
    "deployment_method": "Fishing method",
    "programme_name": "Programme",
    "public": "Public",
    "wigos_ID": "WIGOS ID",
}


class PreProcessBase:
    """
    Shared position processing and fishing gear classification.

    Subclasses set SERIAL_COLUMN and METADATA_COLUMNS.

    Inputs:
        ds -- xarray dataset to be QC'd (see qc_readers.py)
        fisher_metadata -- pandas dataframe with fisher metadata
        attr_file -- attribute yaml file (see attribute_list.yml)
        var_attr_dict_name -- name of the variable attribute dictionary
        global_attr_dict_name -- name of the global attribute dictionary
        metadata_columns -- global attribute name -> spreadsheet column;
            defaults to the class's METADATA_COLUMNS
        add_sitename -- if False, "platform_code" is set to "NA"
        status_dict -- optional dictionary of processing status, updated in place
        logger -- optional logger
    """

    SERIAL_COLUMN: ClassVar[str]
    METADATA_COLUMNS: ClassVar[dict[str, str]]

    def __init__(
        self,
        ds,
        fisher_metadata,
        attr_file="attribute_list.yml",
        var_attr_dict_name="var_attr_info",
        global_attr_dict_name="global_attr_info",
        metadata_columns=None,
        add_sitename=True,
        status_dict=None,
        logger: logging.Logger | None = None,
    ):
        self.ds = ds
        self.fisher_metadata = fisher_metadata
        self.attr_file = attr_file
        self.var_attr_dict_name = var_attr_dict_name
        self.global_attr_dict_name = global_attr_dict_name
        self.metadata_columns = (
            self.METADATA_COLUMNS if metadata_columns is None else metadata_columns
        )
        self.add_sitename = add_sitename
        self.status_dict = status_dict
        self.logger = logger or logging.getLogger(__name__)
        self.filename = self.ds.attrs["raw_data_filename"]

    @staticmethod
    def _int_or(value, default):
        """Return int(value), or `default` if value is missing or not numeric."""
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _update_status(self, values):
        if self.status_dict is not None:
            self.status_dict.update(values)

    def _fail(self, reason):
        self._update_status({"failed": "yes", "failure_mode": reason})

    def _apply_metadata(self, row):
        """Copy one fisher metadata row into the dataset attributes."""
        for attr_name, column in self.metadata_columns.items():
            self.ds.attrs[attr_name] = row[column]

        self.ds.attrs["vessel_id"] = self._int_or(row.get("Vessel id"), "NA")

        serial = self.ds.attrs.get("expected_deck_unit_serial_number")
        self.ds.attrs["expected_deck_unit_serial_number"] = self._int_or(serial, serial)

        public = row.get("Public")
        if public is not None:
            self.ds.attrs["public"] = str(public)

        wigos = row.get("WIGOS ID")
        self.ds.attrs["wigos_id"] = (
            "NA" if wigos is None or pd.isna(wigos) else str(wigos)
        )
        self.ds.attrs["internal_id"] = str(row.iloc[0])

    def _classify_gear(self):
        """
        Match the file being processed to the fisher metadata.

        Returns the last matching row as a one-row DataFrame, or an empty
        DataFrame if there is no match.
        """
        self.ds.attrs["gear_class"] = "unknown"
        try:
            serial = int(self.ds.attrs["moana_serial_number"])
            sn_data = self.fisher_metadata.loc[
                self.fisher_metadata[self.SERIAL_COLUMN] == serial
            ]
            self._update_status(self.ds.attrs)
            t_min = pd.to_datetime(np.min(self.ds["DATETIME"]).values)
            t_max = pd.to_datetime(np.max(self.ds["DATETIME"]).values)
        except Exception:
            self.logger.exception("Could not calculate time range or sn data")
            raise

        try:
            matches = []
            for _, row in sn_data.iterrows():
                # allow up to the start of the day after the return date
                end = pd.to_datetime(
                    row["Date returned"].date() + datetime.timedelta(days=1)
                )
                if t_min >= row["Date supplied"] and t_max <= end:
                    self._apply_metadata(row)
                    self._update_status(self.ds.attrs)
                    matches.append(row)

            if not matches:
                self._fail("No valid time range in fisher metadata.")
                self.logger.info(
                    "No valid time range found in fisher metadata for %s.",
                    self.filename,
                )
            elif len(matches) > 1:
                self._fail(
                    "Multiple entries in fisher metadata for this SN and time range."
                )
                self.logger.error(
                    "Multiple entries found for this SN and time range in fisher "
                    "metadata for %s.",
                    self.filename,
                )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            self.logger.exception("Gear Class calculation failed, labeled as unknown")
            raise ValueError(
                f"Could not assign attribute(s) from csv header due to: {exc!r}"
            ) from exc

        return pd.DataFrame(matches[-1:])

    def _find_bottom(self, cutoff="4 minutes"):
        """
        Flag each point as profile ("P") or deployed ("D") from the time
        since the previous sample.
        """
        self.logger.debug("In preprocess: _find_bottom")
        try:
            times = pd.Series(self.ds["DATETIME"].values)
            t_delta = times.diff().fillna(pd.Timedelta(0))
            phase = np.where(t_delta < pd.Timedelta(cutoff), "P", "D")
        except Exception:
            self.logger.exception("Bottom not found for %s", self.filename)
            raise

        self.ds["PHASE"] = xr.Variable(dims="DATETIME", data=phase)
        self.ds["PHASE"].attrs.update(
            {
                "flag_values": ["P", "D"],
                "flag_meanings": "P indicates the measurement was classified as a profile, D indicates deployed (i.e. bottom, fishing)",
            }
        )

    def _add_variable_attrs(self):
        """Add variable attributes from the attribute file."""
        self.logger.debug("In preprocess: _add_variable_attrs")
        try:
            var_attr_info = load_yaml(self.attr_file, self.var_attr_dict_name)
            for var, (standard_name, units) in (var_attr_info or {}).items():
                if var in self.ds:
                    if standard_name:
                        self.ds[var].attrs["standard_name"] = standard_name
                    if units:
                        self.ds[var].attrs["units"] = units
        except Exception:
            self.logger.exception(
                "Could not assign variable attributes for %s", self.filename
            )
            raise

    def _add_global_attrs(self):
        """Add global attributes from the attribute file."""
        self.logger.debug("In preprocess: _add_global_attrs")
        try:
            global_attr_info = load_yaml(self.attr_file, self.global_attr_dict_name)
            self.ds.attrs.update(global_attr_info or {})
        except Exception:
            self.logger.exception(
                "Could not assign global attributes for %s", self.filename
            )
            raise

    def _set_sitename(self):
        """
        Set "platform_code" from vessel_id, or from the sensor and deck unit
        serial numbers if there is no vessel_id.
        """
        self.logger.debug("In preprocess: _set_sitename")
        try:
            if not self.add_sitename:
                sitename = "NA"
            elif self.ds.attrs["vessel_id"] == "NA":
                sitename = (
                    f"msn{self.ds.attrs['moana_serial_number']}"
                    f"du{self.ds.attrs['deck_unit_serial_number']}"
                )
            else:
                sitename = f"vid{self.ds.attrs['vessel_id']}"
            self.ds.attrs["platform_code"] = sitename
        except Exception:
            self.logger.exception("Could not assign sitename/platform code.")
            raise

    def _process(self):
        """Run all preprocessing steps and return the matched metadata."""
        sn_data = self._classify_gear()
        if self.ds.attrs["gear_class"] != "unknown":
            self.ds = self.ds.dropna(how="any", dim="DATETIME")
            self._find_bottom()
            self._add_variable_attrs()
            self._set_sitename()
            self._add_global_attrs()
            self._update_status(self.ds.attrs)
        return sn_data


class PreProcessMangopare(PreProcessBase):
    """Preprocessing for Mangopare data. run() returns (ds, status_dict)."""

    SERIAL_COLUMN = "Mangopare serial number"
    METADATA_COLUMNS: ClassVar[dict[str, str]] = {
        **COMMON_METADATA_COLUMNS,
        "publication_date": "Publication Date",
    }

    def run(self):
        self._process()
        return (self.ds, self.status_dict)


class PreProcessMoana(PreProcessBase):
    """Preprocessing for Moana data. run() returns (ds, status_dict, sn_data)."""

    SERIAL_COLUMN = "Moana serial number"
    METADATA_COLUMNS: ClassVar[dict[str, str]] = {
        **COMMON_METADATA_COLUMNS,
        "comms": "Comms",
        "metatag": "Metatag",
    }

    def run(self):
        sn_data = self._process()
        return (self.ds, self.status_dict, sn_data)
