function paper_mulog(folder, external_root)
% Evaluate the separately installed MATLAB MuLoG and BM3D packages.
% Run from paper_baselines.py, which creates an isolated MATLAB preferences
% directory and an input/output list in a unique temporary job directory.
assert(nargin == 2 && isfolder(external_root), ...
    'Supply the external MuLoG directory. See EXTERNAL_FILTERS.md.');
addpath(genpath(external_root));
for name = {'bm3d_thr', 'bm3d_wiener'}
    binary = fullfile(external_root, 'denoisers', 'bm3d', [name{1} '.' mexext]);
    assert(isfile(binary), 'Missing compatible BM3D MEX file %s. See EXTERNAL_FILTERS.md.', binary);
end
assert(strcmpi(strrep(prefdir, '\', '/'), strrep(fullfile(folder,'prefs'), '\', '/')), ...
    'Expected a job-specific MATLAB_PREFDIR');
if ~isempty(ver('parallel'))
    ps = parallel.Settings;
    ps.Pool.AutoCreate = false;
end
fprintf('MATLAB %s\n%s\n%s\n%s\n', version, which('mulog'), which('bm3d'), which('BM3D'));
jobs = jsondecode(fileread(fullfile(folder, 'jobs.json')));
for j=1:numel(jobs)
    job = jobs(j);
    img = double(imread(job.input));
    tic;
    [out, ~, ~] = mulog(img, 1, @bm3d, 'T', 6, 'K', 10, 'parallel', false);
    seconds = toc;
    assert(isreal(out) && all(isfinite(out(:))) && isequal(size(img), size(out)));
    out = max(out, 0);
    fprintf('%s  %dx%d  %.3f s\n', job.name, size(img, 1), size(img, 2), seconds);
    release = version;
    save(fullfile(folder, [job.name '.mat']), 'out', 'seconds', 'release', '-v7');
end
end
