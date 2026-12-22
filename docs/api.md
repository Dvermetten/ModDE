# API reference

## Optimising

::: modde.optimizer.fmin

::: modde.optimizer.FminResult

::: modde.optimizer.ModularDE

::: modde.asktell.AskTellDE

::: modde.optimizer.wrap_problem

## Settings and configurations

::: modde._settings.settings_from_dict

::: modde._settings.settings_to_dict

::: modde.configspace.get_configspace

::: modde.configspace.get_presets

::: modde.configspace.preset_names

::: modde.configspace.preset_settings

::: modde.configspace.settings_from_config

::: modde.configspace.config_from_settings

::: modde.configspace.setting_info

::: modde.configspace.module_info

::: modde._tracking.statistic_info

## irace

::: modde.irace.write_irace_files

::: modde.irace.irace_parameters

::: modde.irace.irace_configurations

::: modde.irace.config_from_irace

## Core objects

`modde.Settings`, `modde.Modules`, the option enums (`modde.MutationBase`, ...)
and the low-level optimizer `modde._core.ModularDE` come from the compiled
extension. Their full signatures are in the type stub `modde/_core.pyi` that is
installed with the package, so they show up in your editor.
