#!/usr/bin/env python3
"""
Created on: 23/01/2024 10:34

Author: Shyam Bhuller

Description: 
"""
import os

from rich import print

from apps import (
    xs_normalisation,
    xs_beam_quality_fits,
    xs_beam_scraper_fits,
    xs_photon_selection,
    xs_selection_studies,
    xs_beam_reweight,
    xs_upstream_loss,
    xs_regions,
    xs_analysis_input,
    xs_mach3_input,
    xs_cross_section,
    xs_generate_fit_model
    )

from python.analysis.ntuple import calculate_batches, file_len
from python.analysis.application import ApplicationArguments, argparse, get_template_config
from python.analysis.io import write_json, read_json
from python.analysis.validation import validate


def template_toy_config(toy_parameters_dir : str, n_events : int, seed : int, max_cpus : int, step : float, p_init : float, region_selection : str):
    """ Build the default configuration dictionary for a toy sample.

        Args:
            toy_parameters_dir (str): Directory containing the toy parameter files.
            n_events (int): Number of events to generate.
            seed (int): Random seed for the toy generation.
            max_cpus (int): Maximum number of CPUs to use.
            step (float): Momentum or energy step used by the toy configuration.
            p_init (float): Initial particle momentum.
            region_selection (str): Name of the reconstruction-region selection.

        Returns:
            Any: Toy-generation settings and paths to their input files.
    """
    template = {
        "events" : n_events,
        "step" : step,
        "p_init" : p_init,
        "beam_profile" : f"{toy_parameters_dir}/beam_profile/beam_profile.json",
        "beam_width" : 60,

        "smearing_params" : {
            "KE_init" : f"{toy_parameters_dir}/smearing/KE_init/double_crystal_ball.json",
            "KE_int" : f"{toy_parameters_dir}/smearing/KE_int/double_crystal_ball.json",
            "z_int" : f"{toy_parameters_dir}/smearing/z_int/double_crystal_ball.json"
        },
        "reco_region_fractions" : f"{toy_parameters_dir}/reco_regions/{region_selection}_reco_region_fractions.hdf5",
        "beam_selection_efficiencies" : f"{toy_parameters_dir}/pi_beam_efficiency/beam_selection_efficiencies_true.hdf5",
        "mean_track_score_kde" : f"{toy_parameters_dir}/meanTrackScoreKDE/kdes.dill",
        "pdf_scale_factors" : None,
        "df_format" : "f",
        "modified_PDFs" : None,
        "verbose" : True,
        "seed" : seed,
        "max_cpus" : max_cpus
    }
    return template


def update_config(config, update : dict):
    """ Apply updates to a JSON configuration file.

        Args:
            config (str): Path to the JSON configuration file to update.
            update (dict): Configuration keys and values to merge into the file.
    """
    json_config = read_json(config)
    json_config.update(update)
    write_json(json_config, config)
    print(f"{config} has been updated")
    return


def update_args(processing_args : dict = {}):
    """ Resolve the original command-line arguments and apply processing overrides.

        Args:
            processing_args (dict): Attribute names and values to apply to the resolved arguments.

        Returns:
            argparse.Namespace: Resolved arguments with the supplied overrides.
    """
    new_args = ApplicationArguments.resolve_args(original_args)
    for k, v in processing_args.items():
        setattr(new_args, k, v)
    return new_args


def check_run(args : argparse.Namespace, step : str):
    """ Determine whether a step is requested and is not excluded.

        Args:
            args (argparse.Namespace): Arguments containing run, force, and skip options.
            step (str): Analysis step name to check.

        Returns:
            bool: Whether the step should run.
    """
    return ((step in args.run) or (args.force is True)) and (step not in args.skip)


def step_plan(args : argparse.Namespace, no_data : bool, n_data : list):
    """ Plan analysis steps based on existing outputs and requested options.

        Args:
            args (argparse.Namespace): Resolved analysis configuration and run options.
            no_data (bool): Whether no data input files were specified.
            n_data (list): Event counts for the data input files.

        Returns:
            list[str]: Names of the analysis steps selected for execution.
    """
    existing = os.listdir(args.out) if os.path.isdir(args.out) else []
    steps = [
        ("normalisation", (not no_data) and ((args.norm is None) or ("normalisation" not in existing))),
        ("beam_quality", (not hasattr(args, "mc_beam_quality_fit")) or ((len(n_data) > 0) and (not hasattr(args, "data_beam_quality_fit")))),
        ("beam_scraper", not hasattr(args, "mc_beam_scraper_fit")),
        ("photon_correction", hasattr(args, "shower_correction") and (args.shower_correction["correction_params"] is None)),
        ("selection", not hasattr(args, "selection_masks")),
        ("reweight", ("params" not in args.beam_reweight) and (not no_data)),
        ("upstream_correction", not hasattr(args, "upstream_loss_correction_params")),
        ("region_plots", ("region_plots" not in existing)),
        ("analysis_input", (not hasattr(args, "analysis_input")) and (len(n_data) > 0)),
        ("mach3_input", ("mach3_input" not in existing) and (len(n_data) > 0)),
        ("fit_model", ("fit_model" not in existing)),
        ("cross_section", ("xs_measurement" not in existing)),
    ]

    planned = []
    for step_name, should_run in steps:
        if should_run or check_run(args, step_name):
            planned.append(step_name)

    if args.stop is not None:
        planned = [
            step_name for step_name in planned
            if analysis_options.index(step_name) <= analysis_options.index(args.stop)
        ]

    return planned


def run_validation(args : argparse.Namespace):
    if args.validate is not None:
        validate(f"{args.out}/.hash_dict.json", strict=args.strict)
    return


def main(args):
    os.makedirs(args.out, exist_ok = True)
    if args.create_config:
        write_json(get_template_config(), os.path.join(args.out, args.create_config))
        print(f"template configuration saved as {args.out + args.create_config}")
        exit()
    else:
        print("Checking what steps have already been run")

        if "data" in args.ntuple_files:
            n_data = [file_len(file.file) for file in args.ntuple_files["data"]]
        else:
            n_data = []
        no_data = len(n_data) == 0
        if no_data:
            print("no data file was specified, 'normalisation' and 'beam_reweight' will not run")

        processing_args = calculate_batches(args)
        args = update_args(processing_args)

        planned_steps = step_plan(args, no_data, n_data)
        print("steps to be run before execution:")
        if not planned_steps:
            print(f"  - None")
            print("All required analysis steps have been run, specify which step you would like to run with the --run option, likewise --force to run them all and --stop to indicate at which step to stop at.")
        else:
            for step_name in planned_steps:
                print(f"  - {step_name}")

        if args.dry_run:
            print("Doing a dry run, will not execute any analysis steps")
            return

        #* normalisation 
        if "normalisation" in planned_steps:
            print("calculate beam normalisation")
            xs_normalisation.main(args)
            output_path = args.out + "normalisation/"
            print("outputs: " + output_path)
            norm = read_json(os.path.abspath(output_path + "norm.json"))
            update_config(args.config, {"norm" : norm["norm"]})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "normalisation": return

        #* beam quality
        if "beam_quality" in planned_steps:
            print("run beam quality fit")
            xs_beam_quality_fits.main(args)
            output_path = args.out + "beam_quality/"
            print("outputs: " + output_path)
            target_files = {
            "mc" : "mc_beam_quality_fit_values.json",
            "data" : "data_beam_quality_fit_values.json"
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = os.path.abspath(output_path + v)
            new_config_entry["truncate"] = args.beam_quality_truncate
            update_config(args.config, {"BEAM_QUALITY_FITS" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "beam_quality": return

        #* beam scraper
        if "beam_scraper" in planned_steps:
            print("run beam scraper fit")
            xs_beam_scraper_fits.main(args)
            output_path = args.out + "beam_scraper/"
            print("outputs: " + output_path)
            target_files = {
            "mc" : "mc_beam_scraper_fit_values.json",
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = os.path.abspath(output_path + v)
            new_config_entry["energy_range"] = args.beam_scraper_energy_range
            new_config_entry["energy_bins"] = args.beam_scraper_energy_bins
            update_config(args.config, {"BEAM_SCRAPER_FITS" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "beam_scraper": return

        #* photon energy correction
        if "photon_correction" in planned_steps:
            print("run shower correction")
            xs_photon_selection.main(args)
            output_path = args.out + "shower_energy_correction/"
            print("outputs: " + output_path)
            target_files = {
            "correction_params" : "gaussian.json"
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = os.path.abspath(output_path + v)
            new_config_entry["energy_range"] = args.shower_correction["energy_range"]
            new_config_entry["correction"] = "response"
            update_config(args.config, {"SHOWER_ENERGY_CORRECTION" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "photon_correction": return

        #* selection studies
        if "selection" in planned_steps:
            print("run selection")
            args.mc_only = len(n_data) == 0
            args.nbins = 50
            xs_selection_studies.main(args)

            output_path = args.out
            print("outputs: " + output_path)
            target_files = {
            "mc" : "masks_mc",
            "data" : "masks_data"
            }
            mask_map = {
                "beam" : 'beam_selection_masks.dill',
                "null_pfo" : 'null_pfo_selection_masks.dill',
                "photon" : 'photon_selection_masks.dill',
                "pi0" : 'pi0_selection_masks.dill',
                "pi" : 'pi_selection_masks.dill',
                "loose_pi"  : "loose_pi_selection_masks.dill",
                "loose_photon" : "loose_photon_selection_masks.dill",
                "fiducial" : "fiducial_selection_masks.dill"
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = {i : os.path.abspath(output_path + v + "/" + j) for i, j in mask_map.items() if os.path.isfile(output_path + v + "/" + j)}
            update_config(args.config, {"SELECTION_MASKS" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "selection": return

        #* beam reweight
        if "reweight" in planned_steps:
            print("run beam reweight")
            xs_beam_reweight.main(args)
            output_path = args.out + "beam_reweight/"
            print("outputs: " + output_path)
            target_files = {
            "params" : "gaussian.json", # default choice, rework reweight to include a choice in the config
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = os.path.abspath(output_path + v)
            new_config_entry["strength"] = args.beam_reweight["strength"]
            update_config(args.config, {"BEAM_REWEIGHT" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "reweight": return

        #* upstream correction
        if "upstream_correction" in planned_steps:
            print("run upstream correction")
            args.no_reweight = (not hasattr(args, "beam_reweight")) or ("params" not in args.beam_reweight) 
            xs_upstream_loss.main(args)

            output_path = args.out + "upstream_loss/"
            print("outputs: " + output_path)
            target_files = {
            "correction_params" : "fit_parameters.json",
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = os.path.abspath(output_path + v)
            new_config_entry["cv_function"] = args.upstream_loss_cv_function
            new_config_entry["response"] = args.upstream_loss_response.__name__
            new_config_entry["bins"] = args.upstream_loss_bins
            update_config(args.config, {"UPSTREAM_ENERGY_LOSS" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "upstream_correction": return

        #* region plots
        if "region_plots" in planned_steps:
            print("run region plots")
            xs_regions.main(args)
            # special case where the main config is not updated.
            run_validation(args)
        if args.stop == "region_plots": return

        #* analysis input
        if "analysis_input" in planned_steps:
            print("run analysis input")
            xs_analysis_input.main(args)

            output_path = args.out + "analysis_input/"
            print("outputs: " + output_path)
            target_files = {
            "mc_cheated" : "analysis_input_mc_cheated.dill",
            "mc" : "analysis_input_mc_selected.dill",
            "data" : "analysis_input_data_selected.dill"
            }
            new_config_entry = {}
            files = os.listdir(output_path)
            for k, v in target_files.items():
                if v in files:
                    new_config_entry[k] = os.path.abspath(output_path + v)
            update_config(args.config, {"ANALYSIS_INPUTS" : new_config_entry})
            args = update_args(processing_args) # reload config to continue
            run_validation(args)
        if args.stop == "analysis_input": return

        #* mach3_input
        if "mach3_input" in planned_steps:
            print("run mach3_input")
            xs_mach3_input.main(args)
            run_validation(args)
        if args.stop == "mach3_input": return

        #* fit parameter configuration generation
        if "fit_model" in planned_steps:
            print("run generate fit model")
            xs_generate_fit_model.main(args)
            run_validation(args)
        if args.stop == "cross_section": return

        #* cross section extraction
        if "cross_section" in planned_steps:
            print("run cross section extraction")
            xs_cross_section.main(args)
            run_validation(args)
        if args.stop == "cross_section": return

    return


if __name__ == "__main__":

    analysis_options = ["normalisation", "beam_quality", "beam_scraper", "photon_correction", "selection", "reweight", "upstream_correction", "region_plots", "analysis_input", "mach3_input", "fit_model", "cross_section"]

    parser = argparse.ArgumentParser()
    parser.add_argument("-C", "--create_config", type = str, help = "Create a template configuration with the default selection")
    ApplicationArguments.config(parser)
    ApplicationArguments.output(parser, "analysis/")
    ApplicationArguments.regen(parser)
    parser.add_argument("--skip", type = str, nargs = "+", default = [], choices = analysis_options)
    parser.add_argument("--run", type = str, nargs = "+", default = [], choices = analysis_options)
    parser.add_argument("--force", action = "store_true")
    parser.add_argument("--stop", type = str, default = None, choices = analysis_options)
    parser.add_argument("--dry-run", dest="dry_run", action = "store_true", help = "Print the list of apps to execute without running them.")
    parser.add_argument("--cpus", type = int, default = 1)
    parser.add_argument("-R", "--ROOT", dest = "root", action="store_true", help = "Saves the output to ROOT files in addition to the dill files.")
    parser.add_argument("-v", "--validate", dest = "validate", action="store_true", help="run the validation of produced files.")
    parser.add_argument("--strict", dest = "strict", action = "store_true", help="Strict validation, analysis will fail if validation does not pass.")

    original_args = parser.parse_args()
    
    if (original_args.create_config is None) and (original_args.config is None):
        raise Exception("either supply a configuration file with -c or request a template configuration with -C")
    elif (original_args.create_config is not None) and (original_args.config is not None):
        raise Exception("both -c and -C can't be used")
    elif (original_args.create_config is not None) and (original_args.config is None):
        args = original_args
    else:
        args = update_args()

    print(vars(args))
    main(args)