import os
from pathlib import Path

import xarray as xr
from icecream import ic

from ops_qc.preprocess import PreProcessMoana
from ops_qc.readers import MoanaMetadataReader, MoanaStandardReader
from ops_qc.wrapper import QcWrapper

meta_dir = Path("C:/DFO-MPO/DEV/GitHub/moana-qc/ops_qc/tests/testdata")
metafilename = meta_dir / "Trial_fisherman_database_tests.csv"

data_dir = Path("C:/DFO-MPO/DEV/GitHub/fvon-canada/raw_data_from_Véro/")

netcdf_dir = Path("C:/DFO-MPO/DEV/GitHub/fvon-canada/netcdfs/")
status_dir = Path("C:/DFO-MPO/DEV/GitHub/fvon-canada/status_files/")


def main():
    print("Running MOANA_QC Test")

    # csv_paths = []4
    csv_paths = [str(p) for p in data_dir.glob(pattern="moana*.csv")]

    if csv_paths:  # a glob generator is always truthy, a list isn't
        # Process list of csv files
        qcwrapper = QcWrapper(
            filelist=csv_paths,
            fishing_metafile=str(metafilename),
            out_dir=str(netcdf_dir) + os.sep,
            datareader={"class": "ops_qc.readers.MoanaStandardReader"},
            metareader={"class": "ops_qc.readers.MoanaMetadataReader"},
            preprocessor={"class": "ops_qc.preprocess.PreProcessMoana"},
            qc_class={},  # use the default QC class
            status_file_dir=str(status_dir),
            test_list_1=[
                "impossible_date",
                "impossible_location",
                "impossible_speed",
                "timing_gap",
                "global_range",
                "remove_ref_location",
                "spike",
                "temp_drift",
                "reset_code_check",
                "check_timestamp_overflow",
                "stationary_position_check",  # must follow the location-related tests
            ],
            test_list_2=["start_end_dist_check"],
            ref_lat=44.2660,  # example value: use your test site
            ref_lon=-63.3140,  # decimal degrees, negative for west
        )
        qcwrapper.run()

        # ic(qcwrapper.filelist)
        # ic(qcwrapper._saved_files)
        # ic(qcwrapper._success_files)

        # Output test results
        # for f in qcwrapper._saved_files:
        #     with xr.open_dataset(f) as ds:
        #         print(f)
        #         print("  gear:", ds.attrs.get("gear_class"))
        #         print("  tests:", ds.attrs.get("qc_tests_applied"))
        #         print("  flags:", ds["QC_FLAG"].to_series().value_counts().to_dict())

    else:
        # Process a single csv file

        # Get Metadata
        meta = MoanaMetadataReader(metafile=str(metafilename)).run()
        ic(meta.columns.tolist())
        ic(meta)

        # Get Data
        # filename = meta_dir / "MOANA_0038_13_210624041106.csv"
        filename = data_dir / "MOANA_0880_12_260719092430.csv"
        data = MoanaStandardReader(filename)
        data.skip_rows = 15
        ds = data.run()
        assert isinstance(ds, xr.Dataset)
        var_list = list(ds.keys())
        coord_list = list(ds.coords)
        expected_vars = ["PRESSURE", "TEMPERATURE"]
        expected_coords = ["LATITUDE", "LONGITUDE", "DATETIME"]
        assert all(var_name in var_list for var_name in expected_vars)
        assert all(var_name in coord_list for var_name in expected_coords)
        ic(ds)

        # Pre-process the Moana data file
        ppm = PreProcessMoana(ds=ds, fisher_metadata=meta)
        ic(ppm.ds)


if __name__ == "__main__":
    main()
