%% Simulated beta power

fs = 256;
windowLength = 256;
nfft = windowLength;
overlap = windowLength/2;
folder=fullfile('Results','Modeling','ee_simulations');
mean_beta_power = zeros(20,1);
mean_peak_beta_freqs = zeros(20,1);

% Select the 20 sweep conditions explicitly. The same directory also
% contains the three exact visit simulations and configuration files.
for f = 1:20
    load(fullfile(folder,sprintf('nft_r%.1f.mat',f/10)),'V_e_3d')
    beta_power = zeros(30,30);
    peak_beta_freqs = zeros(30,30);
    for r1 = 1:30
        for r2 = 1:30
            [Pxx,~] = pwelch(squeeze(V_e_3d(:,r1,r2)),windowLength,overlap,nfft,fs);
            beta_power(r1,r2) = mean(Pxx(14:31));
            [~,pf] = max(Pxx(14:31));
            peak_beta_freqs(r1,r2) = pf+12;
        end
    end
    
    mean_beta_power(f) = mean(mean(beta_power));
    mean_peak_beta_freqs(f) = mean(mean(peak_beta_freqs));
end

figure('WindowStyle','normal');
plot(0.1:0.1:2,mean_beta_power)
hold on
scatter(0.1:0.1:2,mean_beta_power,'filled','b')
xlabel('Gcc_ee')
ylabel('Mean beta power')
