"""
Created on: 30/10/2026 16:05

Author: Shyam Bhuller

Description: Functions and classes for reading from / writing to differnt file types.
"""
import json
import warnings

import dill
import awkward as ak
import pandas as pd
import tables
import uproot
import yaml

from python.analysis import validation

def read_dill(file : str):
    """ Opens and serialises object saved as a dill file. May be remaned to a more general method if dill files are used more commonly.

        Args:
            file (str): Dill file.

        Returns:
            any: Loaded object.
    """
    with open(file, "rb") as f:
        obj = dill.load(f)
    return obj


def write_dill(file : str, obj : any) -> str:
    """ Saves object to file.

        Args:
            file (str): File name.
            obj (any): Object to save.

        Returns:
            str: Data content hash for comparison.
    """
    with open(file, "wb") as f:
        dill.dump(obj, f)
    return validation.create_hash_from_data(obj)


def read_json(file : str) -> dict:
    """ Loads a json file.

        Args:
            file (str): File path.

        Returns:
            dict: Unpacked json.
    """
    with open(file, "rb") as f:
        config = json.load(f)
    return config


def write_json(obj : any, file : str) -> str:
    """ Saves an object to a json file. Params should be an object serialisable by json (no numpy arrays etc.).

        Args:
            params (any): Correction parameters.
            file (str): File path.

        Returns:
            str: Data content hash for comparison.
    """
    with open(file, "w") as f:
        json.dump(obj, f, indent = 2)
    return validation.create_hash_from_data(obj)


def append_json(obj : any, file : str) -> str:
    """ Appends an object to a json file. Params should be an object serialisable by json (no numpy arrays etc.).

    Args:
        obj (any): object to save.
        file (str): json file to append to

    Returns:
        str: Data content hash for comparison.
    """
    dictionary = read_json(file)
    dictionary.update(obj)
    write_json(dictionary, file)
    return validation.create_hash_from_data(dictionary)


class FlowList(list):
    pass


def represent_flow_list(dumper, data):
    return dumper.represent_sequence(
        "tag:yaml.org,2002:seq",
        data,
        flow_style=True,
    )


yaml.Dumper.add_representer(FlowList, represent_flow_list)

def write_yaml(obj : dict | list, file : str) -> str:
    """ Write YAML file.

    Args:
        obj (dict | list): Object to write.
        file (str): File path.

    Returns:
        str: Data content hash for comparison.
    """
    with open(file, "w") as f:
        yaml.dump(obj, f, indent = 2, default_flow_style=False, sort_keys=False)
    return validation.create_hash_from_data(obj)


def read_yaml(file : str) -> dict | list:
    """ Read YAML file.

    Args:
        file (str): File path.

    Returns:
        dict | list: Loaded object.
    """
    with open(file, "r") as f:
        return yaml.load(f)


def write_hdf5(file : str, dictionary : dict = None, obj : any = None) -> str:
    """ Write dictionary to a HDF5 file. Will optionally accept a single object or dictionary of objects.

        Args:
            dictionary (dict): Dictionary of objects to save.
            obj (any): single object to be saved.
            file (str): File.

        Returns:
            str: Data content hash for comparison.        
    """
    if (dictionary is None) == (obj is None):
        raise Exception("Either dictionary or object must be chosen (not both).")

    if dictionary is not None:
        d = dictionary
    else:
        d = {"df" : obj}

    with pd.HDFStore(file) as hdf:
        for k, v in d.items():
            hdf.put(k, v)
    return validation.create_hash_from_data(d)


def read_hdf5(file : str) -> pd.DataFrame | dict[pd.DataFrame]:
    """ Reads a HDF5 file and unpacks the contents into pandas dataframes.

        Args:
            file (str): File path.

        Returns:
            pd.DataFrame | dict[pd.DataFrame]: if hdf5 file only has 1 key dict : If hdf5 file contains more than 1 key.
    """
    keys = []
    with tables.open_file(file, driver = "H5FD_CORE") as hdf5file:
        for c in hdf5file.root: 
            keys.append(c._v_pathname[1:])
    if len(keys) == 1:
        return pd.read_hdf(file)
    else:
        return {k : pd.read_hdf(file, k) for k in keys}


class RootIO:
    """ Interface to ROOT file using uproot.

        Args:
            _filename (str): ROOT file to read from or write to.
            _n_events (int): Maximum number of entries to read; non-positive values read all entries.
            _start (int): First entry to read when limiting the number of events.

        Attributes:
            filename (str): ROOT filename.
            n_events (int): Number of events to read. Defaults to -1 (all events).
            start (int): Starting point to read from. Defaults to None.
            Methods:
            get (ak.Array): Load the first available requested branch from the ROOT tree.
            list_ntuples: Print or return branch names from the analysis tree.
    """

    def __init__(self, _filename: str, _n_events: int = -1, _start: int = None):
        """Store the file path and optional entry range for subsequent reads.

            Args:
                _filename (str): ROOT file to read from or write to.
                _n_events (int): Maximum number of entries to read; non-positive values read all entries.
                _start (int): First entry to read when limiting the number of events.
        """
        self.filename = _filename
        self.start = _start
        self.n_events = _n_events

    @staticmethod
    def convert_types(d : dict[dict | ak.Array]) -> dict:
        """ Convert the types from a nested dictionary of awkward arrays being written to a ROOT file.
                                 Optional types (data where there was/is a null entry) is converted to a standard Awkward array type.

            Args:
                d (dict[dict | ak.Array]): Nested dictionary of awkward arrays.

            Returns:
                dict: Converted dictionary. Dictionary is flattened to prevent overwrites in TTree entries.
        """
        d_new = {}
        for k, v in d.items():
            if v is None:
                print(f"Info: data entry {k} is None, this entry will be dropped.")
                continue
            if type(v) == dict:
                for k1, v1 in RootIO.convert_types(v).items():
                    d_new[f"{k}_{k1}"] = v1
            elif isinstance(v.type.content, ak.types.OptionType):
                d_new[k] = ak.Array(v.layout.project())
            else:
                d_new[k] = v
        return d_new


    def write_data(self, vectors : dict = None, histograms : dict = None, overwrite : bool = False) -> str:
        """ Write TTree to a new root file.

            Args:
                vectors (dict): Dictionary of vectors. Vectors must be the same size, can be a nested dictionary of np or Awkward arrays. Defaults to None.
                histograms (dict): Dictionary of Histogram like objects (e.g. output of np.histogram). Can be variable in size. Defaults to None.
                overwrite (bool): Overwrites output file. Defaults to False.

            Returns:
                str: Data content hash for comparison.
        """
        split = self.filename.split("/")
        path = "/".join(split[:-1] + [split[-1].split(".")[0] + ".root"])

        io_obj = uproot.recreate if overwrite is True else uproot.create
        with io_obj(path) as file: # create instead of recreate so we dont accidently overwrite our precious ntuple files.
            # vector like inputs
            if vectors is not None:
                file.mktree("FlatTree_VARS", self.convert_types(vectors))
    
            # histogram like inputs
            if histograms is not None:
                for k, v in histograms.items():
                    file[k] = v

        print(f"TTree Written to {path}")
        return validation.create_hash_from_data(vectors | histograms)


    def read_data(self, item: str) -> ak.Array:
        """ Load ntuple from root file as awkward array.

            Args:
                item (str): Ntuple name in root file.

            Returns:
                ak.Array: Ntuple loaded.
        """
        with uproot.open(self.filename) as file:
            try:
                if self.n_events > 0:
                    for batch in file["pduneana/beamana"].iterate(entry_start = self.start, entry_stop = self.start + self.n_events, step_size = self.n_events, filter_name = item):
                        if len(batch) > 0:
                            return batch[item]
                        else:
                            raise uproot.KeyInFileError(item)
                else:
                    return file["pduneana/beamana"][item].array()
            except uproot.KeyInFileError:
                # print(f"{item} not found in file, moving on...")
                return None


    def get(self, item):
        """Read a branch, or try a list of alternative branch names in order.

            Args:
                item (Any): Branch name or ordered list of candidate branch names.

            Returns:
                Any: The first branch found as an Awkward array, or ``None`` if none of the candidates exists.
        """
        if type(item) is list:
            for i in item:
                out = self.read_data(i)
                if out is not None:
                    return out
            if out is None:
                warnings.warn(f"ntuple names {item} could not be found in the file.")
        else:
            return self.read_data(item)


    def list_ntuples(self, search: str = "", return_keys=False):
        """ List all NTuple entries produced by the analyser.

            Args:
                search (str): Filter NTuple by name (not case sensitive). Defaults to "".
                return_keys (Any): Return matching names instead of printing them.

            Returns:
                    Any: Matching branch names when ``return_keys`` is true; otherwise prints them and returns ``None``.
        """
        with uproot.open(self.filename) as file:
            names = file["pduneana/beamana"].keys()
            keys = [x for x in names if search.casefold() in x.casefold()]
            if return_keys:
                return keys
            else:
                print(keys)
                return