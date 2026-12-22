% The example spectrum illustrates one fit. Inference on gain changes uses the cohort
% summaries and does not depend on this display choice.

% Written with the assistance of ChatGPT 6.3 Astra.

function extract_figure5_example_spectrum
% Recover the example chosen by the original plotting section, without refitting.
root=fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(root,'Scripts','braintrak-master'));
addpath(fullfile(root,'Scripts','corticothalamic-model'));
out=fullfile(root,'Results','Modeling','Figure5_BHFDR_20261214');
if ~exist(out,'dir'),mkdir(out);end
S=load(fullfile(root,'Results','Modeling','all_fits_roi_allsubs_V2.mat'));
names=fieldnames(S);
assert(numel(names)==1,'Expected one stored fit array.');
C=S.(names{1});
subject_index=3;
D=C{subject_index}.fit_data;
differences=zeros(numel(D),1);
for i=1:numel(D)
    differences(i)=mean(D(i).target_P(20:30)-D(i).fitted_P(20:30));
end
[~,electrode_index]=min(abs(differences));
frequency_hz=double(D(electrode_index).target_f(:));
empirical=double(D(electrode_index).target_P(:));
fitted=double(D(electrode_index).fitted_P(:));
E=load(fullfile(root,'Data','elec.mat'));
electrode=E.elec.label{electrode_index};
keep=frequency_hz>=1 & frequency_hz<=60;
example_pearson_r=corr(empirical(keep),fitted(keep));
T=table(frequency_hz,empirical,fitted);
writetable(T,fullfile(out,'example_spectrum.csv'));
save(fullfile(out,'example_spectrum_metadata.mat'),'subject_index','electrode_index',...
    'electrode','example_pearson_r','differences');
metadata=struct('subject_index',subject_index,'electrode_index',electrode_index,...
    'electrode',electrode,'example_pearson_r_1to60',example_pearson_r,...
    'selection','Original script: subject 3, minimum absolute mean target-minus-fit residual at indices20:30',...
    'no_new_spectral_fitting',true);
writelines(jsonencode(metadata,'PrettyPrint',true),fullfile(out,'example_spectrum_metadata.json'));
fprintf('Example: subject index %d, electrode %s (index%d), r=%g\n',...
    subject_index,electrode,electrode_index,example_pearson_r);
end
