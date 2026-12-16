#!/usr/bin/env python3
"""
Created on: 21/09/2026 15:21

Author: Shyam Bhuller

Description: Script that creates the systematics.yaml file for MaCh3 that defines the binning.
"""
import itertools
import os

import numpy as np

from rich import print

from python.analysis import application, io, samples, slices

def make_systematic(proc_info : tuple, init_bin : tuple, end_bin : tuple) -> dict:
    name = f"True{proc_info[0]}-Init_{init_bin[0]}-End_{end_bin[0]}"
    return {
        "Systematic" : {
            "Names" : {"FancyName" : name, "ParameterName" : name}
        },
        "SampleNames" : io.FlowList(["PDSP"]),
        "Mode" : io.FlowList([proc_info[1]["mode"]]),
        "Error" : 0.1,
        "FlatPrior" : True,
        "ParameterBounds" : io.FlowList([0, 4]),
        "ParameterGroup" : "Fit",
        "KinematicCuts" : [
            {"TrueKEInt" : io.FlowList(end_bin[1])},
            {"TrueKEIni" : io.FlowList(init_bin[1])},
            {"TrueEndZ" : io.FlowList(proc_info[1]["z_region"])},
        ],
        "ParameterValues" : {
            "Generator" : 1.0,
            "PreFitValue" : 1.0
        },
        "Type" : "Norm",
        "StepScale" : {
            "MCMC" : 0.01
        }
    }


def slices_to_model_bins(energy_slices : slices.Slices) -> dict[tuple]:
    """ Convert analysis energy slices to MaCh3 initial/end bin ranges.

        Args:
            energy_slices (slices.Slices): Analysis energy-slice definition.

        Returns:
            dict[tuple]: Ordered bin labels mapped to lower and upper energy edges.
    """
    model_bins = [0] + list(energy_slices.edges[::-1]) + [999999]

    bins = {}
    for i in range(len(model_bins)-1):
        if i == 0:
            k = "Under"
        elif i == len(model_bins)-2:
            k = "Over"
        else:
            k = str(i-1)
        bins[k] = np.array([model_bins[i], model_bins[i+1]]).tolist() # guarantee object is a python native type.
    return bins


def get_process_info(process : samples.SampleDefinition, fiducial_volume : list[float]) -> dict:
    """ Derive MaCh3 mode and z-region metadata for each sample process.

        Args:
            process (samples.SampleDefinition): Process definitions and mode mappings.
            fiducial_volume (list[float]): Lower and upper bounds of the fiducial region.

        Returns:
            dict: Process short names mapped to their MaCh3 mode and z-region bounds.
    """
    model_process_info = {}

    for k, v in process.definitions.items():
        definitions =  process.convert_process_definitions_str(str(v[0]))
        if "beam_escapes" in definitions:
            if definitions["beam_escapes"]["op"] == "==" and definitions["beam_escapes"]["value"] == 0: # beam particle does not escape, so events for this process must be within the fv.
                fv = fiducial_volume
            elif definitions["beam_escapes"]["op"] == "==" and definitions["beam_escapes"]["value"] == 1: # beam particle escapes fv for this sample.
                fv = [max(fiducial_volume), 999]
            else:
                fv = [min(fiducial_volume), 999] # ends before fv.
        else:
            fv = (0, 999) # if beam_escapes is not included, then disregard the fv.
        model_process_info[process.short_name[k]] = {"mode" : process.mode[k], "z_region" : fv}
    return model_process_info

@application.main("fit_model")
def main(args : application.argparse.Namespace):

    model_bins = slices_to_model_bins(args.energy_slices)

    process_info = get_process_info(args.process_definitions(), args.fiducial_volume)

    outdir = args.out + "/fit_model/"
    os.makedirs(outdir, exist_ok=True)
    model = {"Systematics" : []}
    for end_bin, init_bin in itertools.combinations_with_replacement(model_bins.items(), 2):
        for proc_info in process_info.items():
            model["Systematics"].append(make_systematic(proc_info, init_bin, end_bin))

    f_name = f"PDSPFitModel.yaml"
    return {f_name : io.write_yaml(model, outdir + f_name)}

if __name__ == "__main__":

    parser = application.argparse.ArgumentParser("Creates systematics yaml file for use with MaCh3.")
    application.ApplicationArguments.config(parser)
    application.ApplicationArguments.output(parser)

    args = application.ApplicationArguments.resolve_args(parser.parse_args())
    print(vars(args))
    main(args)