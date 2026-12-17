function paper_mulog(folder)
% Evaluate unmodified MuLoG/BM3D functions with the public MuLog.m settings.
% Run from paper_baselines.py, which creates an isolated MATLAB preferences
% directory and an input/output list in a unique temporary job directory.
root = fileparts(mfilename('fullpath'));
addpath(genpath(root));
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
    [out, ~, ~] = mulog(img, 1, @bm3d, 'parallel', false);
    seconds = toc;
    assert(isreal(out) && all(isfinite(out(:))) && isequal(size(img), size(out)));
    out = max(out, 0);
    fprintf('%s  %dx%d  %.3f s\n', job.name, size(img, 1), size(img, 2), seconds);
    release = version;
    save(fullfile(folder, [job.name '.mat']), 'out', 'seconds', 'release', '-v7');
end
end
