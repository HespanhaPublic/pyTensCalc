function bench_tenscalc(folder)
% Timings of TensCalc on the problems of bench_pytenscalc.py, for comparison.
%
% Run bench_pytenscalc.py first: it writes the data files folder/data_<problem>.mat. Then, with
% TensCalc, FunParTools and CmexTools on MATLAB's path:
%
%    matlab -sd <folder> -batch "addpath('<repo>/benchmarks'); bench_tenscalc('.')"
%
% The generated solvers go to the current folder. For each problem it measures, with
% class2optimizeCS (MATLAB loop and MATLAB code) and cmex2optimizeCS (loop and code in C), the
% time to build the solver and the median time of repeated solves; the results go to
% folder/timings_tenscalc.json, as {"environment": ..., "load_at_end": ..., "results": [...]}:
% the environment records the machine, the power source, the CPU load, the compiler, MATLAB's
% version and the git commits of TensCalc and pytenscalc; each result records the load before its
% build and its solves, and the generator's options ("parameters").

repeats = 20;
compilerOptimization = '-O1';
problems = {'sls_box_400_32', 'l2_200', 'l1l2_200', 'l1l2_1000', 'mpc_unicycle_200'};
generators = {@class2optimizeCS, @cmex2optimizeCS};
backends = {'matlab', 'cmex'};
startEnvironment = environment();
results = {};
for p = 1:numel(problems)
    name = problems{p};
    data = load(fullfile(folder, ['data_', name, '.mat']));
    for g = 1:numel(generators)
        Tcalculus.clear;
        [problem, mu0, maxIter] = declare(name, data);
        classname = sprintf('tmp_%s_%s', backends{g}, name);
        if g == 1
            args = {'solverVerboseLevel', 1};
        else
            % verbose level 2: below it, the C solver does not compile with clang >= 13
            % (scale4cost set but not used, and CmexTools compiles with -Wall -Werror)
            args = {'solverVerboseLevel', 2, 'compilerOptimization', compilerOptimization};
        end
        args = [{'classname', classname, 'allowSave', false}, args]; %#ok<AGROW>
        loadBeforeBuild = machineLoad();
        t0 = tic;
        generators{g}(problem{:}, args{:});
        build = toc(t0);
        obj = feval(classname);
        setValues(obj, problem, data);
        times = zeros(repeats, 1);
        loadBeforeSolves = machineLoad();
        for k = 1:repeats
            t0 = tic;
            [status, iter, solverTime] = solve(obj, mu0, int32(maxIter), int32(-1));
            times(k) = toc(t0);
        end
        outputs = cell(1, 2);
        [outputs{:}] = getOutputs(obj);
        result = struct('problem', name, 'backend', backends{g}, 'build', build, ...
                        'solve_median', median(times), 'solve_min', min(times), ...
                        'solver_time', solverTime, 'status', status, ...
                        'newton_steps', double(iter) - 1, 'cost', outputs{1}, ...
                        'load_before_build', loadBeforeBuild, ...
                        'load_before_solves', loadBeforeSolves, ...
                        'parameters', parameters(generators{g}, problem, args, mu0, maxIter, ...
                                                 repeats));
        fprintf('%-16s %-6s build %8.2f s, solve %8.2f ms, %3d steps, status %d\n', name, ...
                backends{g}, build, 1000 * median(times), double(iter) - 1, status);
        results{end + 1} = result; %#ok<AGROW>
        clear obj
    end
end
fid = fopen(fullfile(folder, 'timings_tenscalc.json'), 'w');
timings = struct('environment', startEnvironment, 'load_at_end', machineLoad());
timings.results = results;
fprintf(fid, '%s', jsonencode(timings, 'PrettyPrint', true));
fclose(fid);
end

function p = parameters(generator, problem, args, mu0, maxIter, repeats)
% The generator and its options that are plain values (the expressions are left out).
options = [problem, args];
p = struct('generator', func2str(generator), 'mu0', mu0, 'max_iter', maxIter, ...
           'repeats', repeats);
for k = 1:2:numel(options) - 1
    v = options{k + 1};
    if ischar(v) || isstring(v) || (isnumeric(v) && isscalar(v)) || islogical(v)
        p.(options{k}) = v;
    end
end
end

function e = environment()
% The machine, the software and the code the benchmark runs on (no host name).
tenscalcFolder = fileparts(fileparts(which('class2optimizeCS')));
pytenscalcFolder = fileparts(fileparts(mfilename('fullpath')));
e = struct('date', char(datetime('now', 'TimeZone', 'local', ...
                                   'Format', 'yyyy-MM-dd''T''HH:mm:ssZ')), ...
           'machine', struct('arch', computer('arch'), ...
                             'model', command('sysctl -n hw.model'), ...
                             'cpu', command('sysctl -n machdep.cpu.brand_string'), ...
                             'physical_cpus', command('sysctl -n hw.physicalcpu'), ...
                             'logical_cpus', command('sysctl -n hw.logicalcpu'), ...
                             'memory_bytes', command('sysctl -n hw.memsize'), ...
                             'l3_cache_bytes', command('sysctl -n hw.l3cachesize')), ...
           'os', command('sw_vers -productVersion'), ...
           'compiler', firstLine(command('cc --version')), ...
           'matlab', version(), ...
           'tenscalc_commit', command(['git -C "', tenscalcFolder, '" rev-parse HEAD']), ...
           'pytenscalc_commit', command(['git -C "', pytenscalcFolder, '" rev-parse HEAD']), ...
           'load', machineLoad());
end

function s = machineLoad()
% Load of the machine now: load averages, CPU utilization over one second, power source.
usage = regexp(command('top -l 2 -n 0 -s 1 | grep "CPU usage" | tail -1'), ...
               'CPU usage: (.*)', 'tokens', 'once');
if isempty(usage)
    usage = {''};
end
s = struct('load_average', command('sysctl -n vm.loadavg'), ...
           'cpu_usage', strtrim(usage{1}), ...
           'power', firstLine(command('pmset -g batt')));
end

function out = command(text)
% Output of a shell command, trimmed ('' if it fails).
[status, out] = system(text);
if status ~= 0
    out = '';
end
out = strtrim(out);
end

function line = firstLine(text)
line = strtok(text, newline);
end

function [problem, mu0, maxIter] = declare(name, data)
% Arguments of the generator for one problem, as in bench_pytenscalc.py.
switch strtok(name, '_')
  case 'sls'
    N = double(data.N);
    n = double(data.n);
    A = Tvariable('A', [N, n]);
    b = Tvariable('b', N);
    x = Tvariable('x', n);
    J = norm2(A * x - b) / N;
    problem = {'objective', J, 'optimizationVariables', {x}, ...
               'constraints', {x >= 0, x <= .05}, 'outputExpressions', {J, x}, ...
               'parameters', {A, b}};
    mu0 = 1;
    maxIter = 30;
  case 'l2'
    N = double(data.N);
    [measurement, dt1, weight2, position, acceleration] = smoothing(N);
    J = norm2(measurement - position) + weight2 * norm2(acceleration);
    problem = {'objective', J, 'optimizationVariables', {position}, ...
               'outputExpressions', {J, position}, ...
               'parameters', {measurement, dt1, weight2}};
    mu0 = .1;
    maxIter = 100;
  case 'l1l2'
    N = double(data.N);
    [measurement, dt1, weight2, position, acceleration] = smoothing(N);
    weight1acceleration = Tvariable('weight1acceleration', []);
    weight1noise = Tvariable('weight1noise', []);
    noise1 = Tvariable('noise1', N);
    acceleration1 = Tvariable('acceleration1', N - 2);
    noise1abs = Tvariable('noise1abs', N);
    acceleration1abs = Tvariable('acceleration1abs', N - 2);
    J = norm2(measurement - position - noise1) ...
        + weight2 * norm2(acceleration - acceleration1) ...
        + weight1noise * sum(noise1abs, 1) ...
        + weight1acceleration * sum(acceleration1abs, 1);
    problem = {'objective', J, ...
               'optimizationVariables', {position, noise1, acceleration1, noise1abs, ...
                                         acceleration1abs}, ...
               'constraints', {noise1 <= noise1abs, noise1 >= -noise1abs, ...
                               acceleration1 <= acceleration1abs, ...
                               acceleration1 >= -acceleration1abs}, ...
               'outputExpressions', {J, position}, ...
               'parameters', {measurement, dt1, weight1acceleration, weight2, weight1noise}, ...
               'scaleCost', 1, 'desiredDualityGap', 1e-3};
    mu0 = 1;
    maxIter = 100;
  case 'mpc'
    % examples/mpc_unicycle.py (mpcmhe/mpc_unicycle.m), the first solve
    T = double(data.T);
    Ts = Tvariable('Ts', []);
    x = Tvariable('x', [5, T]);
    u = Tvariable('u', [1, T - 1]);
    d = Tvariable('d', [2, 1]);
    xinit = Tvariable('xinit', [5, 1]);
    v = Tvariable('v', []);
    max_u = Tvariable('max_u', []);
    dynamics = {
        x(:, 2:end) == x(:, 1:end - 1) + Ts * [v * (cos(x(3, 1:end - 1)) + cos(x(3, 2:end))) / 2;
                                               v * (sin(x(3, 1:end - 1)) + sin(x(3, 2:end))) / 2;
                                               u;
                                               repmat(d, [1, T - 1])];
        x(:, 1) == xinit};
    J = tsIntegral(sum((x(1:2, :) - x(4:5, :)).^2, 1), Ts);
    problem = {'objective', J, 'optimizationVariables', {u, x}, ...
               'constraints', [dynamics; {u >= -max_u; u <= max_u}], ...
               'outputExpressions', {J, u}, ...
               'parameters', {Ts, v, d, xinit, max_u}, ...
               'addEye2Hessian', true, 'adjustAddEye2Hessian', true, ...
               'scaleInequalities', true, 'useInertia', true};
    mu0 = 1;
    maxIter = 300;
end
end

function [measurement, dt1, weight2, position, acceleration] = smoothing(N)
measurement = Tvariable('measurement', N);
dt1 = Tvariable('dt1', N - 1);
weight2 = Tvariable('weight2acceleration', []);
position = Tvariable('position', N);
velocity = (position(2:end) - position(1:end - 1)) .* dt1;
acceleration = (velocity(2:end) - velocity(1:end - 1)) .* dt1(1:end - 1);
end

function setValues(obj, problem, data)
% Set the parameters and the initial values of the variables from the data file.
k = find(strcmp(problem, 'parameters'));
for v = problem{k + 1}
    feval(['setP_', name(v{1})], obj, value(data.(name(v{1})), v{1}));
end
k = find(strcmp(problem, 'optimizationVariables'));
for v = problem{k + 1}
    feval(['setV_', name(v{1})], obj, value(data.(name(v{1})), v{1}));
end
end

function x = value(x, variable)
% The value with the variable's size: scipy.io.savemat saves vectors as rows, while TensCalc's
% vectors are columns.
s = size(variable);
if numel(s) >= 2
    x = reshape(x, s);
elseif isvector(x)
    x = x(:);
end
end
