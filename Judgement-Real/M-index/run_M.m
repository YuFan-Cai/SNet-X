function results = run_M(input_dir, seed, trials, estimator_root)
% Use a dedicated directory created by reproduce.py --export-mat.
% Example: T = run_M('outputs/published/mats',42,10,'/path/to/m-estimator')
% Each file must contain the unscaled noisy band I and filtered band F.
% Install Raydonal/UNASSISTED separately as described in EXTERNAL_FILTERS.md.
if nargin < 1 || ~isfolder(input_dir)
    error('Specify the directory of I/F MAT pairs exported by reproduce.py');
end
if nargin < 4 || isempty(estimator_root) || ~isfolder(estimator_root)
    error('Pass the external M estimator directory as argument 4. See EXTERNAL_FILTERS.md.');
end
if isempty(seed), seed = 42; end
if isempty(trials), trials = 10; end
validateattributes(seed, {'numeric'}, {'scalar', 'integer', 'nonnegative', 'finite'});
validateattributes(trials, {'numeric'}, {'scalar', 'integer', 'positive', 'finite'});
% Resolve relative paths before changing the MATLAB search path.
[ok, root] = fileattrib(estimator_root);
assert(ok && isscalar(root), 'Specify one M estimator directory.');
helpers = fullfile(root.Name, 'Matlab_files');
files = {fullfile(root.Name, 'ENL_Mean_Estimator.m'), ...
         fullfile(helpers, 'GLCMFeatures.m'), fullfile(helpers, 'Mean_image.m'), ...
         fullfile(helpers, 'estimator_ENL_amplitude.m'), ...
         fullfile(helpers, 'estimator_ENL_intensity.m')};
for k = 1:numel(files)
    if ~isfile(files{k})
        [~, name] = fileparts(files{k});
        error('Missing %s.m in the external M estimator package. See EXTERNAL_FILTERS.md.', name);
    end
end
output_csv = [tempname(input_dir) '.csv'];
prevPath = path;
prevRng = rng;
prevVis = get(groot,'defaultFigureVisible');
cleanupPath = onCleanup(@() path(prevPath));
cleanupRng = onCleanup(@() rng(prevRng));
cleanupVis = onCleanup(@() set(groot,'defaultFigureVisible',prevVis));
% Run the original pushbutton10 callback of the public M estimator.
% Gomez, Ospina & Frery, "Unassisted quantitative evaluation of
% despeckling filters", Remote Sensing 2017, doi:10.3390/rs9040389.
% Usage from a fresh MATLAB batch process with the Image Processing and
% Statistics toolboxes. Each MAT file must contain an I and F pair.
addpath(root.Name, helpers);
for k = 1:numel(files)
    [~, name] = fileparts(files{k});
    if ~strcmp(which(name), files{k})
        error('Another copy of %s shadows the selected M estimator. Use a fresh MATLAB session.', name);
    end
end
set(groot,'defaultFigureVisible','off');
disp(version);
fig = figure('Visible','off');
cleanupFigure = onCleanup(@() delete(fig));
for n = [8 15 16 23 25 26]
    handles.(['edit' num2str(n)]) = uicontrol(fig, 'Style','edit');
end
% Active numeric settings from ENL_Mean_Estimator_OpeningFcn
handles.radiobutton5 = 0;
handles.radiobutton6 = 1;
handles.edit1 = 1;
handles.edit6 = 25;
handles.edit21 = trials;
handles.edit22 = 5;
handles.edit24 = 25;
handles.edit27 = 32;
handles.edit28 = 0.5;
handles.edit48 = 100;
inputs = dir(fullfile(input_dir, '*.mat'));
assert(~isempty(inputs));
fid = fopen(output_csv,'w');
assert(fid ~= -1, 'Cannot write the results CSV.');
clean = onCleanup(@() fclose(fid));
fprintf(fid,'file,seed,blocks,residual,H,H_shuffled,delta_H,M\n');
for j = 1:length(inputs)
    pair = load(fullfile(inputs(j).folder,inputs(j).name));
    I = double(pair.I);
    F = double(pair.F);
    assert(ismatrix(I) && isreal(I) && isreal(F) && isequal(size(I),size(F)), ...
           'Expected two real, equally sized bands.');
    assert(all(isfinite(I(:))) && all(isfinite(F(:))), 'Non-finite I/F values.');
    % Match Evaluation.py on a copy, preserving the unmodified MAT files.
    I(I==0)=1;
    F(F==0)=1;
    handles.popupmenu1 = struct('Noisy_image',I,'Filtered_image',F,'Ratio_image',I./F);
    rng(seed,'twister');
    ENL_Mean_Estimator('pushbutton10_Callback',fig,[],handles);
    result = guidata(fig);
    m = result.pushbutton10;
    M = m.ENL_MEAN * handles.edit28 + handles.edit48 * m.Variation * (1-handles.edit28);
    fprintf(fid,'%s,%d,%s,%.15g,%.15g,%.15g,%.15g,%.15g\n',inputs(j).name,seed,...
        get(handles.edit25,'String'),m.ENL_MEAN,m.Homogeneity,m.Homogeneity_disordered,m.Variation,M);
    fprintf('%s: %.10g\n',inputs(j).name,M);
end
clear cleanupFigure
clear clean
results = readtable(output_csv);
[~, basename, ext] = fileparts(output_csv);
fprintf('Saved %s%s in the input directory.\n',basename,ext);
disp(results);
end
