% Preserve the fitted and empirical frequency grid when restricting the comparison
% band. A spectrum correlation describes shape and can be high in the presence of a
% scale difference.

% Written with the assistance of ChatGPT Astra 6.3.

function extract_rrw_spectral_fit_metrics
% Extract electrode- and participant-level RRW spectral fit metrics.
% Baseline is the unconstrained fit; follow-up visits use the constrained
% all-gain fits used for the mechanistic longitudinal comparison.

root_dir = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root_dir, 'Scripts', 'braintrak-master'));

spec = {
    'Baseline',       'all_fits_roi_allsubs_V2.mat';
    'Immediate post', 'all_fits_roi_allsubs_V3_fixed_allgains.mat';
    '1 month',        'all_fits_roi_allsubs_V4_fixed_allgains.mat'};

rows = {};
spectral_rows = {};
for iv = 1:size(spec,1)
    visit = spec{iv,1};
    in_file = fullfile(root_dir, 'Results', 'Modeling', spec{iv,2});
    S = load(in_file);
    names = fieldnames(S);
    C = S.(names{1});

    for isub = 1:numel(C)
        if isempty(C{isub}) || isempty(C{isub}.fit_data)
            continue
        end
        D = C{isub}.fit_data;
        target_stack = nan(100, numel(D));
        fitted_stack = nan(100, numel(D));
        for ich = 1:numel(D)
            f = double(D(ich).target_f(:));
            obs = double(D(ich).target_P(:));
            pred = double(D(ich).fitted_P(:));
            target_stack(1:numel(obs),ich) = log10(max(obs, realmin));
            fitted_stack(1:numel(pred),ich) = log10(max(pred, realmin));
            for irange = 1:3
                if irange == 1
                    keep = f >= 2 & f <= 45;
                    range_name = '2-45 Hz';
                elseif irange == 2
                    keep = f >= 2 & f <= 30;
                    range_name = '2-30 Hz';
                else
                    keep = f >= 1 & f <= 100;
                    range_name = '1-100 Hz';
                end
                x = log10(max(obs(keep), realmin));
                y = log10(max(pred(keep), realmin));
                r = corr(x, y, 'Rows', 'complete');
                rmse = sqrt(mean((x-y).^2, 'omitnan'));
                mae = mean(abs(x-y), 'omitnan');
                rows(end+1,:) = {visit, isub, ich, range_name, r, rmse, mae, ...
                    double(D(ich).fitted_chisq)}; %#ok<AGROW>
            end
        end
        mean_target = mean(target_stack, 2, 'omitnan');
        mean_fitted = mean(fitted_stack, 2, 'omitnan');
        for ifreq = 1:100
            spectral_rows(end+1,:) = {visit, isub, ifreq, ...
                mean_target(ifreq), mean_fitted(ifreq)}; %#ok<AGROW>
        end
    end
    clear S C D
end

T = cell2table(rows, 'VariableNames', ...
    {'visit','subject_index','electrode_index','frequency_range', ...
     'log_spectrum_r','log10_rmse','log10_mae','fitted_chisq'});

out_dir = fullfile(root_dir, 'Results', 'Modeling', 'ReviewerFrequencyValidation');
if ~exist(out_dir, 'dir'); mkdir(out_dir); end
writetable(T, fullfile(out_dir, 'rrw_spectral_fit_metrics_by_electrode.csv'));

G = groupsummary(T, {'visit','subject_index','frequency_range'}, ...
    {'mean','median'}, {'log_spectrum_r','log10_rmse','log10_mae','fitted_chisq'});
writetable(G, fullfile(out_dir, 'rrw_spectral_fit_metrics_by_participant.csv'));

SPECTRA = cell2table(spectral_rows, 'VariableNames', ...
    {'visit','subject_index','frequency_hz','mean_log10_empirical','mean_log10_fitted'});
writetable(SPECTRA, fullfile(out_dir, 'rrw_group_spectra_by_participant.csv'));
end
