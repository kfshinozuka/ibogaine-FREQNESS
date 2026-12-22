% Keep the fitted vector in the documented order. The default 30 by 30 grid gives 900
% nodes, each driven by the same set of model parameters.

function write_nftsim_conf_direct_new(theta9, confPath, varargin)
    % theta9 = [G_ee, G_ei, G_ese, G_esre, G_srs, alpha, beta, t0, EMGa]
    % Validate inputs
    if any(isnan(theta9(1:end-1))) || any(isinf(theta9(1:end-1)))
        error('Invalid parameters in theta9: contains NaN or Inf');
    end

    p = inputParser;
    addParameter(p, 'tmax', 60);
    addParameter(p, 'dt', 2^-13);
    addParameter(p, 'nx', 30);
    addParameter(p, 'ny', 30);
    addParameter(p, 'Qmax', 340);
    addParameter(p, 'sigma', 3.8e-3);
    addParameter(p, 'theta', 12.9e-3);
    addParameter(p, 'gamma_e', 116);
    addParameter(p, 'range_e', 0.086);
    addParameter(p, 'noise_s', 1e-5);
    addParameter(p, 'save_decim', 32);
    parse(p, varargin{:});
    o = p.Results;

    % Map gains -> nu
    [G_ee, G_ei, G_ese, G_esre, G_srs, alpha, beta, t0] = deal(theta9(1), theta9(2), theta9(3), theta9(4), theta9(5), theta9(6), theta9(7), theta9(8));
    rho = o.Qmax / (4 * o.sigma);
    nu_ee = G_ee / rho;
    g = sqrt(abs(G_ei));
    nu_ei = -(g / rho);
    nu_ie = (g / rho);
    nu_ii = nu_ei;
    G_ee_eff = G_ee / max(1 - G_ei, 1e-6);
    nu_ee_eff = G_ee_eff / rho;
    a = sqrt(abs(G_srs));
    if G_srs < 0
        G_sr = -a;
        G_rs = a;
    else
        G_sr = -a;
        G_rs = -a;
    end
    nu_sr = G_sr / rho;
    nu_rs = G_rs / rho;
    G_es = sqrt(max(G_ese, 0));
    G_se = sqrt(max(G_ese, 0));
    nu_es = G_es / rho;
    nu_se = G_se / rho;
    nu_is = nu_es;
    G_re = (G_es ~= 0 && G_sr ~= 0) * (G_esre / (G_es * G_sr));
    nu_re = G_re / rho;
    nu_sn = 0.1*G_ee/rho;

    % Ensure exact integers for time/decimation
    assert(abs(o.tmax / o.dt - round(o.tmax / o.dt)) < 1e-9, 'tmax must be integer multiple of dt');
    save_every = o.save_decim * o.dt;

    % Write file with explicit error handling
    fid = fopen(confPath, 'wt', 'n', 'US-ASCII');
    if fid == -1
        error('Cannot open %s for writing', confPath);
    end
    c = onCleanup(@() fclose(fid));

    % ---- header: Time and Deltat on SAME line; Nodes ----
    fprintf(fid, 'Time: %.17g Deltat: %.17g\n', o.tmax, o.dt);
    fprintf(fid, 'Nodes: %d Longside nodes: %d\n\n', o.nx * o.ny, o.nx);

    % ---- connection matrix with NUMERIC ids ----
    fprintf(fid, 'Connection matrix:\nFrom: 1 2 3 4 5\nTo 1: 1 2 0 3 0\nTo 2: 4 5 0 6 0\nTo 3: 7 0 0 8 0\nTo 4: 9 0 10 0 11\nTo 5: 0 0 0 0 0\n\n');

    % ---- populations ----
    % 1: Excitatory
    fprintf(fid, 'Population 1: Excitatory\n');
    fprintf(fid, 'Length: 0.5\n');
    fprintf(fid, 'Q: 7.591590455\n');
    fprintf(fid, 'Firing: Function: Sigmoid Theta: %.6g Sigma: %.6g Qmax: %g\n', o.theta, o.sigma, o.Qmax);
    fprintf(fid, ' Dendrite 1: alpha: %g beta: %g\n', alpha, beta);
    fprintf(fid, ' Dendrite 2: alpha: %g beta: %g\n', alpha, beta);
    fprintf(fid, ' Dendrite 3: alpha: %g beta: %g\n\n', alpha, beta);

    % 2: Inhibitory
    fprintf(fid, 'Population 2: Inhibitory\n');
    fprintf(fid, 'Length: 0.5\n');
    fprintf(fid, 'Q: 7.591590455\n');
    fprintf(fid, 'Firing: Function: Sigmoid Theta: %.6g Sigma: %.6g Qmax: %g\n', o.theta, o.sigma, o.Qmax);
    fprintf(fid, ' Dendrite 4: alpha: %g beta: %g\n', alpha, beta);
    fprintf(fid, ' Dendrite 5: alpha: %g beta: %g\n', alpha, beta); 
    fprintf(fid, ' Dendrite 6: alpha: %g beta: %g\n\n', alpha, beta);  

    % 3: Reticular
    fprintf(fid, 'Population 3: Reticular\n');
    fprintf(fid, 'Length: 0.5\n');
    fprintf(fid, 'Q: 19.85307944\n');
    fprintf(fid, 'Firing: Function: Sigmoid Theta: %.6g Sigma: %.6g Qmax: %g\n', o.theta, o.sigma, o.Qmax);
    fprintf(fid, ' Dendrite 7: alpha: %g beta: %g\n', alpha, beta);
    fprintf(fid, ' Dendrite 8: alpha: %g beta: %g\n\n', alpha, beta);

    % 4: Relay
    fprintf(fid, 'Population 4: Relay\n');
    fprintf(fid, 'Length: 0.5\n');
    fprintf(fid, 'Q: 5.055302\n');
    fprintf(fid, 'Firing: Function: Sigmoid Theta: %.6g Sigma: %.6g Qmax: %g\n', o.theta, o.sigma, o.Qmax);
    fprintf(fid, ' Dendrite 9: alpha: %g beta: %g\n', alpha, beta);
    fprintf(fid, ' Dendrite 10: alpha: %g beta: %g\n', alpha, beta);
    fprintf(fid, ' Dendrite 11: alpha: %g beta: %g\n\n', alpha, beta);

    % 5: Stimulation
    fprintf(fid, 'Population 5: Stimulation\n');
    fprintf(fid, 'Length: 0.5\n');
    fprintf(fid, ' Stimulus: White - Onset: 0 Mean: 1 ASD: 7.071067811865475e-05\n\n');
    

    % ---- propagators (match numeric ids; Wave has Range & gamma) ----
    fprintf(fid, 'Propagator 1: Wave - Tau: 0 Range: %g gamma: %g\n', o.range_e, o.gamma_e);
    fprintf(fid, 'Propagator 2: Map - Tau: 0\n');
    fprintf(fid, 'Propagator 3: Map - Tau: %.17g\n', round((t0/2)/o.dt)*o.dt);
    fprintf(fid, 'Propagator 4: Wave - Tau: 0 Range: %g gamma: %g\n', o.range_e, o.gamma_e);    
    fprintf(fid, 'Propagator 5: Map - Tau: 0\n');
    fprintf(fid, 'Propagator 6: Map - Tau: %.17g\n', round((t0/2)/o.dt)*o.dt);
    fprintf(fid, 'Propagator 7: Wave - Tau: %.17g Range: %g gamma: %g\n', round((t0/2)/o.dt)*o.dt, o.range_e, o.gamma_e);
    fprintf(fid, 'Propagator 8: Map - Tau: 0\n');
    fprintf(fid, 'Propagator 9: Wave - Tau: %.17g Range: %g gamma: %g\n', round((t0/2)/o.dt)*o.dt, o.range_e, o.gamma_e);    
    fprintf(fid, 'Propagator 10: Map - Tau: 0\n');
    fprintf(fid, 'Propagator 11: Map - Tau: 0\n\n');

    % ---- couplings (numeric ids) ----
    fprintf(fid, 'Coupling 1: Map - nu: %.12g\n', nu_ee);
    fprintf(fid, 'Coupling 2: Map - nu: %.12g\n', nu_ei);
    fprintf(fid, 'Coupling 3: Map - nu: %.12g\n', nu_es);
    fprintf(fid, 'Coupling 4: Map - nu: %.12g\n', nu_ie);
    fprintf(fid, 'Coupling 5: Map - nu: %.12g\n', nu_ii);
    fprintf(fid, 'Coupling 6: Map - nu: %.12g\n', nu_is);
    fprintf(fid, 'Coupling 7: Map - nu: %.12g\n', nu_re);
    fprintf(fid, 'Coupling 8: Map - nu: %.12g\n', nu_rs);
    fprintf(fid, 'Coupling 9: Map - nu: %.12g\n', nu_se);   
    fprintf(fid, 'Coupling 10: Map - nu: %.12g\n', nu_sr);  
    fprintf(fid, 'Coupling 11: Map - nu: %.12g\n\n', nu_sn);    

    % ---- noise (numeric population index for S) ----
    % fprintf(fid, 'Noise %d: White - D: %.12g\n\n', 3 + o.include_I, o.noise_s);

    % choose an exact multiple of dt for saving
    Interval = save_every;  % e.g., save_every = 32*dt earlier
    
    fprintf(fid,'Output: Node: All Start: 0 Interval: %.17g\n', Interval);
    fprintf(fid,'Population: 1.V\n');      % or 1.Q if you want firing rate
    fprintf(fid,'Dendrite:\n');
    fprintf(fid,'Propagator: 1.phi\n');    % make sure '1' matches your Wave propagator index
    fprintf(fid,'Coupling:\n');

end
