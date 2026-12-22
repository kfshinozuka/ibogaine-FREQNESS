% Run the baseline fit before using its parameters in constrained follow-up fits.
% Inspect failed channels before aggregating. The archived sections expect the
% visit-specific fit objects in the workspace.

% Archived sections. Run each fit separately with the visit-specific inputs.
% The fixed-gain comparison uses saved V2, V3 and V4 fits.
%% Fit braintrak per electrode

% Setup
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Scripts/corticothalamic-model'))
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Scripts/braintrak-master'))
load(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/powerPerChannel_V2.mat'))

f = (1:100)';
all_fits_roi_allsubs_V2 = cell(size(powerPerSource_V2,3),1);

ip = java.net.InetAddress.getLocalHost.getHostAddress().string;
pctconfig('hostname',ip);
parpool;
parfor sub = 1:size(powerPerSource_V2,3)
    linear_psds = squeeze(powerPerSource_V2(:,:,sub));  % [nROI x nCols]
    all_fits_roi = [];

    for i = 1:size(linear_psds,1)

        P = double(linear_psds(i,2:101)).';    % 100x1

        % ---- Fit with retries and a fresh model each time ----
        fit_ok = false; this_fit_roi = [];
        for attempt = 1:3
            try
                % Prefer RRW for resting-state; switch to .full if needed
                model = bt.model.full;      % or bt.model.full
                model.set_electrodes(1);

                rng(1 + 1000*sub + i + attempt);   % reproducible-ish per ROI
                this_fit_roi = bt.fit(model, f, P, 2e4);
                fit_ok = true;
                break
            catch ME
                if ~contains(ME.message, 'Initial point must have valid parameters')
                    warning('Sub %d ROI %d attempt %d: %s', sub, i, attempt, ME.message);
                end
            end
        end
        if ~fit_ok
            warning('Skipping Sub %d ROI %d after 3 init failures.', sub, i);
            continue
        end

        % ---- Accumulate feather ----
        if isempty(all_fits_roi)
            all_fits_roi = bt.feather(model, this_fit_roi.fit_data, this_fit_roi.plot_data);
        else
            all_fits_roi.insert(this_fit_roi.fit_data, this_fit_roi.plot_data);
        end
        all_fits_roi.compress;
    end

    all_fits_roi_allsubs_V2{sub} = all_fits_roi;
    fprintf('Finished subject %d\n', sub);
end

save('all_fits_roi_allsubs_V2_high_accept.mat', 'all_fits_roi_allsubs_V2')

%% Fix alpha, beta, t0, EMGa - per electrode

% Setup
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Scripts/corticothalamic-model'))
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Scripts/braintrak-master'))
load(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/powerPerChannel_V3.mat'))
load(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/all_fits_roi_allsubs_V2.mat'))

f = (1:100)';
all_fits_roi_allsubs_V2 = all_fits_roi_allsubs;
all_fits_roi_allsubs_V3_fixed = cell(size(powerPerSource_V3,3),1);

ip = java.net.InetAddress.getLocalHost.getHostAddress().string;
pctconfig('hostname',ip);
parpool;

parfor sub = 1:size(powerPerSource_V3,3)
    linear_psds = squeeze(powerPerSource_V3(:,:,sub));  % [nROI x nCols]
    all_fits_roi = [];

    for i = 1:size(linear_psds,1)

        P = double(linear_psds(i,2:101)).';    % 100x1

        % ---- Fit with retries and a fresh model each time ----
        fit_ok = false; this_fit_roi = [];
        for attempt = 1:3
            try
                % --- Baseline full fit already done ---
                fit0   = all_fits_roi_allsubs_V2{sub};
                theta0 = fit0.fit_data(i).fitted_params(:).';                 % 1×9 baseline
                names  = string(fit0.model.param_names);
    
                % --- Free/fix mask ---
                fixed_mask = true(1, numel(names));
                fixed_mask(names=="Gee") = false;                        
                fixed_mask(names=="Gei") = false;                        
                fixed_mask(names=="Gese") = false;   
                fixed_mask(names=="Gesre") = false;                        
                fixed_mask(names=="Gsrs") = false;                                    

                % Build skip mask: 0 = free, 1 = fixed, 2 = fixed-special (only for t0)
                skip = ones(1, numel(names));                              % default: fix all
                skip(names=="Gee")  = 0;                                   % free CC
                skip(names=="Gei")  = 0;                                   % free CC
                skip(names=="Gese")  = 0;                                   % free CC
                skip(names=="Gesre")  = 0;                                   % free CC
                skip(names=="Gsrs")  = 0;                                   % free CC            
                skip(names=="t0")   = 1;                                   % fixed t0 with cache speedup
                 
                rng(1 + 1000*sub + i + attempt);   % reproducible-ish per ROI
    
                % Ensure the initial vector is strictly inside bounds & prior support
                m = bt.model.full;
                m.set_electrodes(1);
                [~, prior_pp] = m.initialize_fit(f, P);
                lims = m.limits;                                           % 2×9
                eps = max(1e-12, 1e-6*abs(theta0));                        % tiny interior margin
                init = min(max(theta0, lims(1,:)+eps), lims(2,:)-eps);     % clamp inside (strict)
                
                % Prepare the model (this sets skip_fit inside the class and builds caches)
                m.prepare_for_fit(f, P, init, prior_pp, skip);
                
                % Now run the fitter. Prefer calling the lower-level routine so your INIT is honored:
                npts = 1e5;                                                % chain length you use at baseline
                [this_fit_roi, post, ar] = bt.core.fit_spectrum(m, f, P, prior_pp, init, npts, [], skip, false);
                
                % Result vector at this timepoint:
                fit_ok = true;

                break
            catch ME
                if ~contains(ME.message, 'Initial point must have valid parameters')
                    warning('Sub %d ROI %d attempt %d: %s', sub, i, attempt, ME.message);
                end
            end
        end
        if ~fit_ok
            warning('Skipping Sub %d ROI %d after 3 init failures.', sub, i);
            continue
        end

        % ---- Accumulate feather ----
        if isempty(all_fits_roi)
            all_fits_roi = bt.feather(m, this_fit_roi.fit_data, this_fit_roi.plot_data);
        else
            all_fits_roi.insert(this_fit_roi.fit_data, this_fit_roi.plot_data);
        end
        all_fits_roi.compress;
    end

    all_fits_roi_allsubs_V3_fixed{sub} = all_fits_roi;
    fprintf('Finished subject %d\n', sub);
end

save('all_fits_roi_allsubs_V3_fixed_allgains.mat', 'all_fits_roi_allsubs_V3_fixed', '-v7.3')


%% Compare xyz - fixed alpha, beta, t0, EMGa

% Keep the three gain coordinates together for each subject and electrode. The
% corresponding weight array records fit quality for later channel aggregation.
all_xyz_V2 = zeros(30,64,3);
all_wchan_V2 = NaN(30,64);
for sub = 1:length(all_fits_roi_allsubs_V2)
    num_valid_elec = length(all_fits_roi_allsubs_V2{sub}.plot_data);
    if num_valid_elec < 64
        all_xyz_V2(sub,:,:) = NaN(64,3);
        continue 
    end
    for el = 1:64
        all_xyz_V2(sub,el,:) = all_fits_roi_allsubs_V2{sub}.fit_data(el).xyz;
    end
    chi2 = [all_fits_roi_allsubs_V2{sub}.fit_data.fitted_chisq].';     
    all_wchan_V2(sub,:) = 1 ./ max(chi2, eps); 
end

allNaN = squeeze(all(all(isnan(all_xyz_V2), 2), 3));   % m x 1 logical vector
all_xyz_V2 = all_xyz_V2(~allNaN,:,:);
all_wchan_V2(all(isnan(all_wchan_V2),2), :) = [];

mean_subs_x_V2 = mean(squeeze(all_xyz_V2(:,:,1)),1);
mean_chans_x_V2 = mean(squeeze(all_xyz_V2(:,:,1)),2);
wmedian_chans_x_V2 = zeros(size(all_xyz_V2,1),1);
for sub = 1:size(all_xyz_V2,1)
    wmedian_chans_x_V2(sub) = wmedian(squeeze(all_xyz_V2(sub,:,1)),all_wchan_V2(sub,:));
end
mean_subs_y_V2 = mean(squeeze(all_xyz_V2(:,:,2)),1);
mean_chans_y_V2 = mean(squeeze(all_xyz_V2(:,:,2)),2);
wmedian_chans_y_V2 = zeros(size(all_xyz_V2,1),1);
for sub = 1:size(all_xyz_V2,1)
    wmedian_chans_y_V2(sub) = wmedian(squeeze(all_xyz_V2(sub,:,2)),all_wchan_V2(sub,:));
end
mean_subs_z_V2 = mean(squeeze(all_xyz_V2(:,:,3)),1);
mean_chans_z_V2 = mean(squeeze(all_xyz_V2(:,:,3)),2);
wmedian_chans_z_V2 = zeros(size(all_xyz_V2,1),1);
for sub = 1:size(all_xyz_V2,1)
    wmedian_chans_z_V2(sub) = wmedian(squeeze(all_xyz_V2(sub,:,3)),all_wchan_V2(sub,:));
end

all_xyz_V3_fixed = zeros(30,64,3);
all_wchan_V3_fixed = NaN(30,64);
for sub = 1:length(all_fits_roi_allsubs_V3_fixed)
    num_valid_elec = length(all_fits_roi_allsubs_V3_fixed{sub}.plot_data);
    if num_valid_elec < 64
        all_xyz_V3_fixed(sub,:,:) = NaN(64,3);
        continue 
    end
    for el = 1:64
        all_xyz_V3_fixed(sub,el,:) = all_fits_roi_allsubs_V3_fixed{sub}.fit_data(el).xyz;
    end
    chi2 = [all_fits_roi_allsubs_V3_fixed{sub}.fit_data.fitted_chisq].';     
    all_wchan_V3_fixed(sub,:) = 1 ./ max(chi2, eps); 
end

allNaN = squeeze(all(all(isnan(all_xyz_V3_fixed), 2), 3));   % m x 1 logical vector
all_xyz_V3_fixed = all_xyz_V3_fixed(~allNaN,:,:);
all_wchan_V3_fixed(all(isnan(all_wchan_V3_fixed),2), :) = [];

mean_subs_x_V3_fixed = mean(squeeze(all_xyz_V3_fixed(:,:,1)),1);
mean_chans_x_V3_fixed = mean(squeeze(all_xyz_V3_fixed(:,:,1)),2);
wmedian_chans_x_V3_fixed = zeros(size(all_xyz_V3_fixed,1),1);
for sub = 1:size(all_xyz_V3_fixed,1)
    wmedian_chans_x_V3_fixed(sub) = wmedian(squeeze(all_xyz_V3_fixed(sub,:,1)),all_wchan_V3_fixed(sub,:));
end
mean_subs_y_V3_fixed = mean(squeeze(all_xyz_V3_fixed(:,:,2)),1);
mean_chans_y_V3_fixed = mean(squeeze(all_xyz_V3_fixed(:,:,2)),2);
wmedian_chans_y_V3_fixed = zeros(size(all_xyz_V3_fixed,1),1);
for sub = 1:size(all_xyz_V3_fixed,1)
    wmedian_chans_y_V3_fixed(sub) = wmedian(squeeze(all_xyz_V3_fixed(sub,:,2)),all_wchan_V3_fixed(sub,:));
end
mean_subs_z_V3_fixed = mean(squeeze(all_xyz_V3_fixed(:,:,3)),1);
mean_chans_z_V3_fixed = mean(squeeze(all_xyz_V3_fixed(:,:,3)),2);
wmedian_chans_z_V3_fixed = zeros(size(all_xyz_V3_fixed,1),1);
for sub = 1:size(all_xyz_V3_fixed,1)
    wmedian_chans_z_V3_fixed(sub) = wmedian(squeeze(all_xyz_V3_fixed(sub,:,3)),all_wchan_V3_fixed(sub,:));
end

all_xyz_V4_fixed = zeros(27,64,3);
all_wchan_V4_fixed = NaN(27,64);
for sub = 1:length(all_fits_roi_allsubs_V4_fixed)
    num_valid_elec = length(all_fits_roi_allsubs_V4_fixed{sub}.plot_data);
    if num_valid_elec < 64
        all_xyz_V4_fixed(sub,:,:) = NaN(64,3);
        continue 
    end
    for el = 1:64
        all_xyz_V4_fixed(sub,el,:) = all_fits_roi_allsubs_V4_fixed{sub}.fit_data(el).xyz;
    end
    chi2 = [all_fits_roi_allsubs_V4_fixed{sub}.fit_data.fitted_chisq].';     
    all_wchan_V4_fixed(sub,:) = 1 ./ max(chi2, eps); 
end

allNaN = squeeze(all(all(isnan(all_xyz_V4_fixed), 2), 3));   % m x 1 logical vector
all_xyz_V4_fixed = all_xyz_V4_fixed(~allNaN,:,:);
all_wchan_V4_fixed(all(isnan(all_wchan_V4_fixed),2), :) = [];

mean_subs_x_V4_fixed = mean(squeeze(all_xyz_V4_fixed(:,:,1)),1);
mean_chans_x_V4_fixed = mean(squeeze(all_xyz_V4_fixed(:,:,1)),2);
wmedian_chans_x_V4_fixed = zeros(size(all_xyz_V4_fixed,1),1);
for sub = 1:size(all_xyz_V4_fixed,1)
    wmedian_chans_x_V4_fixed(sub) = wmedian(squeeze(all_xyz_V4_fixed(sub,:,1)),all_wchan_V4_fixed(sub,:));
end
mean_subs_y_V4_fixed = mean(squeeze(all_xyz_V4_fixed(:,:,2)),1);
mean_chans_y_V4_fixed = mean(squeeze(all_xyz_V4_fixed(:,:,2)),2);
wmedian_chans_y_V4_fixed = zeros(size(all_xyz_V4_fixed,1),1);
for sub = 1:size(all_xyz_V4_fixed,1)
    wmedian_chans_y_V4_fixed(sub) = wmedian(squeeze(all_xyz_V4_fixed(sub,:,2)),all_wchan_V4_fixed(sub,:));
end
mean_subs_z_V4_fixed = mean(squeeze(all_xyz_V4_fixed(:,:,3)),1);
mean_chans_z_V4_fixed = mean(squeeze(all_xyz_V4_fixed(:,:,3)),2);
wmedian_chans_z_V4_fixed = zeros(size(all_xyz_V4_fixed,1),1);
for sub = 1:size(all_xyz_V4_fixed,1)
    wmedian_chans_z_V4_fixed(sub) = wmedian(squeeze(all_xyz_V4_fixed(sub,:,3)),all_wchan_V4_fixed(sub,:));
end

% Suppose y1, y2, y3 are column vectors of length N
N2 = length(mean_chans_x_V2);
N3 = length(mean_chans_x_V3_fixed);
N4 = length(mean_chans_x_V4_fixed);
subj2 = [(1:14)'; (16:30)'];
subj3 = [(1:14)'; (16:30)'];
subj4 = [1; (4:5)'; (7:14)'; (16:30)'];
subj = [subj2; subj3; subj4];
time = [repmat("V2", N2, 1); repmat("V3", N3, 1); repmat("V4", N4, 1)];

mean_chans_x = [mean_chans_x_V2; mean_chans_x_V3_fixed; mean_chans_x_V4_fixed];                       % stack dependent variable
T_mean_chans_x = table(subj, time, mean_chans_x, ...
    'VariableNames', {'subject','time','mean_chans_x'});
writetable(T_mean_chans_x, 'mean_chans_x_fixed.csv');

wmedian_chans_x = [wmedian_chans_x_V2; wmedian_chans_x_V3_fixed; wmedian_chans_x_V4_fixed];                       % stack dependent variable
T_wmedian_chans_x = table(subj, time, wmedian_chans_x, ...
    'VariableNames', {'subject','time','wmedian_chans_x'});
writetable(T_wmedian_chans_x, 'wmedian_chans_x_fixed.csv');

mean_chans_y = [mean_chans_y_V2; mean_chans_y_V3_fixed; mean_chans_y_V4_fixed];                       % stack dependent variable
T_mean_chans_y = table(subj, time, mean_chans_y, ...
    'VariableNames', {'subject','time','mean_chans_y'});
writetable(T_mean_chans_y, 'mean_chans_y_fixed.csv');

wmedian_chans_y = [wmedian_chans_y_V2; wmedian_chans_y_V3_fixed; wmedian_chans_y_V4_fixed];                       % stack dependent variable
T_wmedian_chans_y = table(subj, time, wmedian_chans_y, ...
    'VariableNames', {'subject','time','wmedian_chans_y'});
writetable(T_wmedian_chans_y, 'wmedian_chans_y_fixed.csv');

mean_chans_z = [mean_chans_z_V2; mean_chans_z_V3_fixed; mean_chans_z_V4_fixed];                       % stack dependent variable
T_mean_chans_z = table(subj, time, mean_chans_z, ...
    'VariableNames', {'subject','time','mean_chans_z'});
writetable(T_mean_chans_z, 'mean_chans_z_fixed.csv');

wmedian_chans_z = [wmedian_chans_z_V2; wmedian_chans_z_V3_fixed; wmedian_chans_z_V4_fixed];                       % stack dependent variable
T_wmedian_chans_z = table(subj, time, wmedian_chans_z, ...
    'VariableNames', {'subject','time','wmedian_chans_z'});
writetable(T_wmedian_chans_z, 'wmedian_chans_z_fixed.csv');

%% Median and IQR of fits

load(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/all_fits_roi_allsubs_V2.mat'))
all_fits_roi_allsubs_V2 = all_fits_roi_allsubs;
load(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/all_fits_roi_allsubs_V3_fixed_allgains.mat'))
load(fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/all_fits_roi_allsubs_V4_fixed_allgains.mat'))
chisq_V2 = [];
chisq_V3 = [];
chisq_V4 = [];
for s = 1:30
    if s == 15
        continue
    end
    for el = 1:64
        chisq_V2 = [chisq_V2; all_fits_roi_allsubs_V2{s}.fit_data(el).fitted_chisq];
    end
end
for s = 1:30
    if s == 15
        continue
    end    
    for el = 1:64      
        chisq_V3 = [chisq_V3; all_fits_roi_allsubs_V3_fixed{s}.fit_data(el).fitted_chisq];
    end
end
for s = 1:30
    if s == 12
        continue
    end    
    for el = 1:64
        chisq_V4 = [chisq_V4; all_fits_roi_allsubs_V4_fixed{s}.fit_data(el).fitted_chisq];
    end
end
