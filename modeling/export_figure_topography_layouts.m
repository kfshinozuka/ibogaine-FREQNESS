% Layout coordinates place sensor labels on the page. They are for display.
% Anatomical contrasts use the montage coordinates in the analysis scripts.

% Written with the assistance of ChatGPT Astra 6.3.

%% Export the exact 2-D layouts used by resubmission topographies.

clear; clc;
projectDir = '.';
ft_defaults;

% Empirical layout: identical construction to plot_resubmission_effect_size_figures.m.
mainSets = dir(fullfile(projectDir, 'Data', 'EEG', '*.set'));
mainData = load(fullfile(mainSets(1).folder, mainSets(1).name), '-mat');
mainElec = eeglab_chanlocs_to_ft(mainData.EEG.chanlocs);
cfg = [];
cfg.elec = mainElec;
cfg.channel = mainElec.label;
mainLayout = ft_prepare_layout(cfg);
main_labels = mainLayout.label;
main_pos = mainLayout.pos;

% Simulated layout: FieldTrip's canonical BioSemi64 layout.
cfg = [];
cfg.layout = 'biosemi64.lay';
simLayout = ft_prepare_layout(cfg);
sim_labels = simLayout.label;
sim_pos = simLayout.pos;

outFile = fullfile(projectDir, 'Results', 'Modeling', 'figure_topography_layouts.mat');
save(outFile, 'main_labels', 'main_pos', 'sim_labels', 'sim_pos');
fprintf('Saved %s\n', outFile);

function elec = eeglab_chanlocs_to_ft(chanlocs)
    n = numel(chanlocs);
    elec = [];
    elec.label = reshape({chanlocs.labels}, [], 1);
    elec.chanpos = zeros(n, 3);
    for i = 1:n
        elec.chanpos(i, :) = [chanlocs(i).X, chanlocs(i).Y, chanlocs(i).Z];
    end
    elec.elecpos = elec.chanpos;
    elec.chantype = repmat({'eeg'}, n, 1);
    elec.chanunit = repmat({'uV'}, n, 1);
    elec.unit = 'mm';
end
