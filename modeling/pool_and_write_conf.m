% Aggregate channel fits within a participant before averaging across participants.
% The resulting pooled parameters are shared over the neural-field sheet.

%% All subjects


theta_pool_allsubs = zeros(length(all_fits_roi_allsubs_V3_fixed),8);
for sub = 1:length(all_fits_roi_allsubs_V3_fixed)
    Theta = all_fits_roi_allsubs_V3_fixed{sub}.fitted_params;   % rows = electrodes, cols = 9 params
    chi2 = [all_fits_roi_allsubs_V3_fixed{sub}.fit_data.fitted_chisq].';          % E×1
    % Channel weights from inverse chi^2
    wchan = 1 ./ max(chi2, eps);                            % E×1, guard zeros
    for p = 1:8
        vp = Theta(:,p);
        theta_pool_allsubs(sub,p) = wmedian(vp, wchan);
    end
end

confPath = fullfile(fileparts(fileparts(mfilename('fullpath'))),'Results/Modeling/ct_pooled_high_accept_allsubs_V3_fixed.conf');
write_nftsim_conf_direct_new(mean(theta_pool_allsubs), confPath)

type(confPath)
