% Sort values and carry their weights through the same permutation. Return the first
% value reaching half the cumulative weight, including an exact tie.

function wm = wmedian(vals, w)
% Weighted median along the first dimension (vals: E×1, w: E×1)
mask = isfinite(vals) & isfinite(w) & (w>0);
vals = vals(mask); w = w(mask);
if isempty(vals)
    wm = NaN; return
end
[w_sorted, ix] = sort(vals);
w = w(ix);
cw = cumsum(w) / sum(w);
k = find(cw>=0.5, 1, 'first');
wm = w_sorted(k);
end
