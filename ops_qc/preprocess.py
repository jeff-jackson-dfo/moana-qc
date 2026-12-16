import datetime
import logging

import numpy as np
import pandas as pd
import xarray as xr

from ops_qc.utils import load_yaml

metadata_columns = {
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
    "comms": "Comms",
    "metatag": "Metatag",
}


class PreProcessMangopare:
    """
    Mangopare position processing and fishing gear classification.
    Inputs:
        ds -- xarray dataset including data to be QC'd
            Generated using qc_readers.py, see for defaults.
        fisher_metadata -- pandas dataframe with Mangopare fisher metadata
            Generated using qc_readers.py, see for defaults.
        attr_file -- attribute yaml file, see attribute_list.yml in
            python package directory ops_qc/
        status_dict -- dictionary with file processing status info,
            if not already provided, will start with empty dict.  If
            provided, will update dict with new processing info.
        var_attr_dict_name -- string, name of dictionary in attr_file
            that contains variable attribute information
        global_attr_dict_name -- string, name of dictionary in attr_file
            that contains global attribute information
        metadata_columns -- dictionary that contains netcdf global attribute
            names paired with corresponding column name in fisher metadata
            spreadsheet
        add_sitename -- boolean, set "platform_code" global attribute to
            vessel_id from fisher metadata spreadsheet (true) or NA (false)
        status_dict -- dictionary that keeps track of qc failures and
            is updated throughout the process

    Returns:
        self.ds -- xarray dataset updated with preprocessing information
        self.status_dict -- updated status_dict with any new error information
    """

    def __init__(
        self,
        ds,
        fisher_metadata,
        attr_file="attribute_list.yml",
        var_attr_dict_name="var_attr_info",
        global_attr_dict_name="global_attr_info",
        metadata_columns=metadata_columns,
        add_sitename=True,
        status_dict=None,
        logger: logging.Logger | None = None,
    ):
        self.ds = ds
        self.fisher_metadata = fisher_metadata
        self.attr_file = attr_file
        self.var_attr_dict_name = var_attr_dict_name
        self.global_attr_dict_name = global_attr_dict_name
        self.metadata_columns = metadata_columns
        self.add_sitename = add_sitename
        self.status_dict = status_dict
        self.logger = logger or logging.getLogger(__name__)
        self.filename = self.ds.attrs["raw_data_filename"]

    @staticmethod
    def _int_or(value, default):
        """Return int(value), or `default` if value is missing or not numeric."""
        try:
            return int(value)
        except (TypeError, ValueError):  # None, NaN, "abc", etc.
            return default

    def _classify_gear(self):
        """
        Takes fisher metadata spreadsheet info and matches it with the file being
        processed.  Also adds vessel email to dataset attributes.
        Inputs include self.fisher_metadata from qc_readers.load_fisher_metadata and
        self.df from qc_readers.load_moana_standard/
        """
        self.ds.attrs["gear_class"] = "unknown"
        try:
            ms = int(self.ds.attrs["moana_serial_number"])
            sn_data = self.fisher_metadata.loc[
                self.fisher_metadata["Mangopare serial number"] == ms
            ]
            if self.status_dict is not None:
                self.status_dict.update(self.ds.attrs)
            t_min = pd.to_datetime(np.min(self.ds["DATETIME"]).values)
            t_max = pd.to_datetime(np.max(self.ds["DATETIME"]).values)
        except Exception:
            self.logger.exception("Could not calculate time range or sn data")
            raise

        try:
            time_check = 0
            for _, row in sn_data.iterrows():
                # round max date to the first minute of the next day in spreadsheet
                if t_min >= row["Date supplied"] and t_max <= pd.to_datetime(
                    row["Date returned"].date() + datetime.timedelta(days=1)
                ):
                    for attrname, rowname in self.metadata_columns.items():
                        self.ds.attrs[attrname] = row[rowname]

                    self.ds.attrs["vessel_id"] = self._int_or(
                        row.get("Vessel id"), "NA"
                    )

                    # keep the original value if it can't be converted
                    serial = self.ds.attrs.get("expected_deck_unit_serial_number")
                    self.ds.attrs["expected_deck_unit_serial_number"] = self._int_or(
                        serial, serial
                    )

                    public = row.get("Public")
                    if public is not None:
                        self.ds.attrs["public"] = str(public)

                    wigos = row.get("WIGOS ID")
                    self.ds.attrs["wigos_id"] = (
                        "NA" if wigos is None or pd.isna(wigos) else str(wigos)
                    )

                    self.ds.attrs["internal_id"] = str(row.iloc[0])

                    time_check += 1
                    if self.status_dict is not None:
                        self.status_dict.update(self.ds.attrs)

            if time_check < 1:
                if self.status_dict is not None:
                    self.status_dict.update(
                        {
                            "failed": "yes",
                            "failure_mode": "No valid time range in fisher metadata.",
                        }
                    )
                self.logger.info(
                    "No valid time range found in fisher metadata for %s.",
                    self.filename,
                )
            elif time_check > 1:
                if self.status_dict is not None:
                    self.status_dict.update(
                        {
                            "failed": "yes",
                            "failure_mode": "Multiple entries in fisher metadata for this SN and time range.",
                        }
                    )
                self.logger.error(
                    "Multiple entries found for this SN and time range in fisher "
                    "metadata, skipping %s.",
                    self.filename,
                )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            self.logger.exception("Gear Class calculation failed, labeled as unknown")
            raise ValueError(
                f"Could not assign attribute(s) from csv header due to: {exc!r}"
            ) from exc

    def _find_bottom(self, cutoff="4 minutes"):
        """
        Uses timedelta to assign profile (PROF) or deployed (DEPL) status
        to each datapoint in fishing gear deployment.  Used to estimate average bottom or fishing
        temperature.
        Currently a big mess.  But xarray was being annoying and I don't
        know why I can't figure out how to subtract two times to get a
        datetime timedelta NOT an int!!!
        """
        try:
            cutoff = pd.Timedelta(cutoff)
            df = self.ds.to_dataframe()
            df.reset_index(inplace=True)
            times = df["DATETIME"]
            t_delta = (times - times.shift()).fillna(pd.Timedelta("0 days"))
            cat = np.empty(len(self.ds["TEMPERATURE"]))
            cat[:] = "D"
            cat[t_delta < cutoff] = "P"
        except Exception:
            cat = np.empty(len(self.ds["TEMPERATURE"]))
            self.logger.exception(
                "Bottom not found for {self.filename}, np.nan applied instead"
            )
            raise

        self.ds["PHASE"] = xr.Variable(dims="DATETIME", data=cat)
        self.ds["PHASE"].attrs.update(
            {
                "flag_values": ["P", "D"],
                "flag_meanings": "P indicates the measurement was classified as a profile, D indicates deployed (i.e. bottom, fishing)",
            }
        )

    def _add_variable_attrs(self):
        """
        Loads local variable attributes from attribute file.
        [Uses the local variable dictionary at the start of this file
        to specify the name and units for each var.]
        Example dictionary: var_attr_info = {'LATITUDE':['latitude','units']}
        """
        try:
            var_attr_info = load_yaml(self.attr_file, self.var_attr_dict_name)
            if var_attr_info is not None:
                for var, [standard_name, units] in var_attr_info.items():
                    if var in self.ds:
                        if standard_name:
                            self.ds[var].attrs.update({"standard_name": standard_name})
                        if units:
                            self.ds[var].attrs.update({"units": units})
        except Exception:
            self.logger.exception(
                f"Could not assign variable attributes for {self.filename}"
            )
            raise

    def _add_global_attrs(self):
        """
        Loads global variable attributes from attribute file.
        """
        try:
            global_attr_info = load_yaml(self.attr_file, self.global_attr_dict_name)
            if global_attr_info is not None:
                for var, varinfo in global_attr_info.items():
                    self.ds.attrs[var] = varinfo
        except Exception:
            self.logger.exception(
                f"Could not assign global attributes for {self.filename}"
            )
            raise

    def _set_sitename(self):
        """
        Add site_name to dataset attributes for use in ingestion into the
        obs-api. If vessel_id is provided use that.  Otherwise, create
        a sitename of form NA{mangopare sn}DU{deck unit sn} which should
        be unique for each vessel (but not guaranteed).
        """
        try:
            if not self.add_sitename:
                sitename = "NA"
            elif self.ds.attrs["vessel_id"] == "NA":
                sitename = f"msn{self.ds.attrs['moana_serial_number']}du{self.ds.attrs['deck_unit_serial_number']}"
            else:
                sitename = f"vid{self.ds.attrs['vessel_id']}"
            self.ds.attrs["platform_code"] = sitename
        except Exception:
            self.logger.exception("Could not assign sitename/platform code.")
            raise

    def run(self):
        self._classify_gear()
        if self.ds.attrs["gear_class"] != "unknown":
            # self._calc_positions()
            self.ds = self.ds.dropna(how="any", dim="DATETIME")
            self._find_bottom()
            self._add_variable_attrs()
            self._set_sitename()
            self._add_global_attrs()
            if self.status_dict is not None:
                self.status_dict.update(self.ds.attrs)
        return (self.ds, self.status_dict)


class PreProcessMoana:
    """
    Moana position processing and fishing gear classification.
    Inputs:
        ds -- xarray dataset including data to be QC'd
            Generated using qc_readers.py, see for defaults.
        fisher_metadata -- pandas dataframe with Moana fisher metadata
            Generated using qc_readers.py, see for defaults.
        attr_file -- attribute yaml file, see attribute_list.yml in
            python package directory ops_qc/
        status_dict -- dictionary with file processing status info,
            if not already provided, will start with empty dict.  If
            provided, will update dict with new processing info.
        var_attr_dict_name -- string, name of dictionary in attr_file
            that contains variable attribute information
        global_attr_dict_name -- string, name of dictionary in attr_file
            that contains global attribute information
        metadata_columns -- dictionary that contains netcdf global attribute
            names paired with corresponding column name in fisher metadata
            spreadsheet
        add_sitename -- boolean, set "platform_code" global attribute to
            vessel_id from fisher metadata spreadsheet (true) or NA (false)
        status_dict -- dictionary that keeps track of qc failures and
            is updated throughout the process

    Returns:
        self.ds -- xarray dataset updated with preprocessing information
        self.status_dict -- updated status_dict with any new error information
    """

    def __init__(
        self,
        ds,
        fisher_metadata,
        attr_file="attribute_list.yml",
        var_attr_dict_name="var_attr_info",
        global_attr_dict_name="global_attr_info",
        metadata_columns=metadata_columns,
        add_sitename=True,
        status_dict=None,
        logger: logging.Logger | None = None,
    ):

        self.ds = ds
        self.fisher_metadata = fisher_metadata
        self.attr_file = attr_file
        self.var_attr_dict_name = var_attr_dict_name
        self.global_attr_dict_name = global_attr_dict_name
        self.metadata_columns = metadata_columns
        self.add_sitename = add_sitename
        self.status_dict = status_dict
        self.logger = logger or logging.getLogger(__name__)
        self.filename = self.ds.attrs["raw_data_filename"]

    @staticmethod
    def _int_or(value, default):
        """Return int(value), or `default` if value is missing or not numeric."""
        try:
            return int(value)
        except (TypeError, ValueError):  # None, NaN, "abc", etc.
            return default

    def _classify_gear(self):
        """
        Takes fisher metadata spreadsheet info and matches it with the file being
        processed.  Also adds vessel email to dataset attributes.
        Inputs include self.fisher_metadata from qc_readers.load_fisher_metadata and
        self.df from qc_readers.load_moana_standard/
        """
        self.ds.attrs["gear_class"] = "unknown"
        try:
            ms = int(self.ds.attrs["moana_serial_number"])
            sn_data = self.fisher_metadata.loc[
                self.fisher_metadata["Mangopare serial number"] == ms
            ]
            if self.status_dict is not None:
                self.status_dict.update(self.ds.attrs)
            t_min = pd.to_datetime(np.min(self.ds["DATETIME"]).values)
            t_max = pd.to_datetime(np.max(self.ds["DATETIME"]).values)
        except (KeyError, TypeError, ValueError):
            self.logger.exception("Could not calculate time range or sn data")
            raise

        try:
            time_check = 0
            for _, row in sn_data.iterrows():
                # round max date to the first minute of the next day in spreadsheet
                if t_min >= row["Date supplied"] and t_max <= pd.to_datetime(
                    row["Date returned"].date() + datetime.timedelta(days=1)
                ):
                    for attrname, rowname in self.metadata_columns.items():
                        self.ds.attrs[attrname] = row[rowname]

                    self.ds.attrs["vessel_id"] = self._int_or(
                        row.get("Vessel id"), "NA"
                    )

                    # keep the original value if it can't be converted
                    serial = self.ds.attrs.get("expected_deck_unit_serial_number")
                    self.ds.attrs["expected_deck_unit_serial_number"] = self._int_or(
                        serial, serial
                    )

                    public = row.get("Public")
                    if public is not None:
                        self.ds.attrs["public"] = str(public)

                    wigos = row.get("WIGOS ID")
                    self.ds.attrs["wigos_id"] = (
                        "NA" if wigos is None or pd.isna(wigos) else str(wigos)
                    )

                    self.ds.attrs["internal_id"] = str(row.iloc[0])

                    time_check += 1
                    if self.status_dict is not None:
                        self.status_dict.update(self.ds.attrs)

            if time_check < 1:
                if self.status_dict is not None:
                    self.status_dict.update(
                        {
                            "failed": "yes",
                            "failure_mode": "No valid time range in fisher metadata.",
                        }
                    )
                self.logger.info(
                    "No valid time range found in fisher metadata for %s.",
                    self.filename,
                )
            elif time_check > 1:
                if self.status_dict is not None:
                    self.status_dict.update(
                        {
                            "failed": "yes",
                            "failure_mode": "Multiple entries in fisher metadata for this SN and time range.",
                        }
                    )
                self.logger.error(
                    "Multiple entries found for this SN and time range in fisher "
                    "metadata, skipping %s.",
                    self.filename,
                )
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            self.logger.exception("Gear Class calculation failed, labeled as unknown")
            raise ValueError(
                f"Could not assign attribute(s) from csv header due to: {exc!r}"
            ) from exc

    def _find_bottom(self, cutoff="4 minutes"):
        """
        Uses timedelta to assign profile (PROF) or deployed (DEPL) status
        to each datapoint in fishing gear deployment.  Used to estimate average bottom or fishing
        temperature.
        Currently a big mess.  But xarray was being annoying and I don't
        know why I can't figure out how to subtract two times to get a
        datetime timedelta NOT an int!!!
        """
        self.logger.error("In preprocess: _find_bottom")
        try:
            cutoff = pd.Timedelta(cutoff)
            df = self.ds.to_dataframe()
            df.reset_index(inplace=True)
            times = df["DATETIME"]
            t_delta = (times - times.shift()).fillna(pd.Timedelta("0 days"))
            cat = np.empty(len(self.ds["TEMPERATURE"]))
            cat[:] = "D"
            cat[t_delta < cutoff] = "P"
        except Exception:
            cat = np.empty(len(self.ds["TEMPERATURE"]))
            self.logger.exception(
                "Bottom not found for {self.filename}, np.nan applied instead."
            )
            raise

        self.ds["PHASE"] = xr.Variable(dims="DATETIME", data=cat)
        self.ds["PHASE"].attrs.update(
            {
                "flag_values": ["P", "D"],
                "flag_meanings": "P indicates the measurement was classified as a profile, D indicates deployed (i.e. bottom, fishing)",
            }
        )

    def _add_variable_attrs(self):
        """
        Loads local variable attributes from attribute file.
        [Uses the local variable dictionary at the start of this file
        to specify the name and units for each var.]
        Example dictionary: var_attr_info = {'LATITUDE':['latitude','units']}
        """
        self.logger.error("In preprocess: _add_variable_attrs")
        try:
            var_attr_info = load_yaml(self.attr_file, self.var_attr_dict_name)
            if var_attr_info is not None:
                for var, [standard_name, units] in var_attr_info.items():
                    if var in self.ds:
                        if standard_name:
                            self.ds[var].attrs.update({"standard_name": standard_name})
                        if units:
                            self.ds[var].attrs.update({"units": units})
        except Exception:
            self.logger.exception(
                f"Could not assign variable attributes for {self.filename}"
            )
            raise

    def _add_global_attrs(self):
        """
        Loads global variable attributes from attribute file.
        """
        self.logger.error("In preprocess: _add_global_attrs")
        try:
            global_attr_info = load_yaml(self.attr_file, self.global_attr_dict_name)
            if global_attr_info is not None:
                for var, varinfo in global_attr_info.items():
                    self.ds.attrs[var] = varinfo
        except Exception:
            self.logger.exception(
                f"Could not assign global attributes for {self.filename}"
            )

    def _set_sitename(self):
        """
        Add site_name to dataset attributes for use in ingestion into the
        obs-api. If vessel_id is provided use that.  Otherwise, create
        a sitename of form NA{moana sn}DU{deck unit sn} which should
        be unique for each vessel (but not guaranteed).
        """
        self.logger.error("In preprocess: _set_sitename")
        try:
            if not self.add_sitename:
                sitename = "NA"
            elif self.ds.attrs["vessel_id"] == "NA":
                sitename = f"msn{self.ds.attrs['moana_serial_number']}du{self.ds.attrs['deck_unit_serial_number']}"
            else:
                sitename = f"vid{self.ds.attrs['vessel_id']}"
            self.ds.attrs["platform_code"] = sitename
        except Exception:
            self.logger.exception("Could not assign sitename/platform code.")
            raise

    def run(self):
        sn_data = self._classify_gear()
        if self.ds.attrs["gear_class"] != "unknown":
            # self._calc_positions()
            self.ds = self.ds.dropna(how="any", dim="DATETIME")
            self._find_bottom()
            self._add_variable_attrs()
            self._set_sitename()
            self._add_global_attrs()
            if self.status_dict is not None:
                self.status_dict.update(self.ds.attrs)
        return (self.ds, self.status_dict, sn_data)
