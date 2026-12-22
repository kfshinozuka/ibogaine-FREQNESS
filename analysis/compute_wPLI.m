% Each matrix entry summarizes consistency of the imaginary cross-spectrum for a
% pair. Zero-lag coupling contributes no imaginary component, which distinguishes
% this from covariance-based GED.

function WPLI = compute_wPLI(data, fpass, fs) 

% COMPUTE_WPLI Compute weighted Phase-Lag Index among all channel pairs. 
% data: 2D matrix of size [N_channels x N_timepoints]. 
% fs: sampling frequency in Hz. 
% fpass: 2-element vector [fLow fHigh] specifying passband (e.g. [8 12] for alpha). 
% % Returns: 
% WPLI: N x N matrix of wPLI values.

% == 2) Band-pass filter each channel to isolate your desired band ==
% Here we use a simple FIR filter example. You may replace with IIR, etc.
bpOrder = 2*round(fs); % basic rule-of-thumb for FIR length
filtCoeffs = fir1(bpOrder, [fpass(1)/(fs/2), fpass(2)/(fs/2)]); 
data_filt = filtfilt(filtCoeffs, 1, data.').'; 
% data_filt remains size [numCh x numTime], bandpassed.

% == 3) Compute analytic signal & phase via Hilbert transform ==
% hilbert() in MATLAB returns the analytic signal whose angle is the instantaneous phase.
analyticSignal = hilbert(data_filt.').'; 
% Size: [numCh x numTime]

% == 4) Compute cross-spectral imaginary component across the epoch ==
%    We'll do a single-epoch approach. If you need multiple epochs, 
%    you would loop over them and average. 
%
%    For channels i and j:
%      cross-spectra X_{ij}(t) = conj(analyticSignal(i,t)) * analyticSignal(j,t)
%    Then imaginary part: Im(X_{ij}(t)).
%
%    Weighted Phase Lag Index (wPLI) is:
%       wPLI =  | E[ Im(X_{ij}(t)) ] |  /  E[ |Im(X_{ij}(t))| ]
%    where E[...] denotes the average over time t.

p1 = size(analyticSignal,1);
WPLI = zeros(p1);

% We will accumulate the imaginary cross-spectra over time
for i = 1:p1
    for j = i+1:p1
        % Multiply the analytic signals, only the imaginary component matters for wPLI
        crossSig = analyticSignal(i,:) .* conj(analyticSignal(j,:));
        imagCross = imag(crossSig); % imaginary part at each time point

        % Weighted Phase Lag Index
        num = abs(mean(imagCross, 2));    % | E[ Im(X_{ij}(t)) ] |
        den = mean(abs(imagCross), 2);    % E[ |Im(X_{ij}(t))| ]

        wpli_val = 0;
        if den > 0
            wpli_val = num / den;
        end

        WPLI(i,j) = wpli_val;
        WPLI(j,i) = wpli_val; % symmetric
    end
end
