function mpcmhe_unicycle_tenscalc(folder, nSteps)
% Reference results of TensCalc's examples/mpcmhe/mpcmhe_unicycle.m, for
% examples/mpcmhe_unicycle.py.
%
% The MATLAB example without its prompt and its plots: the same solver (cmex2equilibriumLatentCS,
% T = 80, L = 30, forward-Euler dynamics of a unicycle pursuer and a velocity-controlled evader as
% latent constraints), the same data and random numbers (seed 0), and nSteps steps of the MPC-MHE
% loop (400 in the example; the first L steps apply a zero control and only collect
% measurements). With TensCalc, FunParTools and CmexTools on MATLAB's path:
%
%    matlab -sd <folder> -batch "addpath('<repo>/benchmarks'); mpcmhe_unicycle_tenscalc('.', 400)"
%
% The generated solver goes to the current folder. The history goes to
% folder/mpcmhe_unicycle_tenscalc.mat: for each step, the state xinit, the applied control u and
% disturbance d, the measurement noise drawn (nNoise), the cost J, the status and the number of
% iterations; the number of regenerations of the solver (nRegenerations); and the starting point,
% data and outputs of the first solve (x0Start1, x1Start1, uStart1, dStart1, uPast1, yPast1,
% uFuture1, d1, x1, J1, iter1).
%
% When a solve fails at its first iteration with status 4 (a zero pivot: TensCalc's C code fixes
% the LU pivots when the solver is generated), the example asks to recreate the solver, which then
% chooses its pivots from the Newton matrix saved by the failed solve ('allowSave'); this script
% does so and solves again, up to 30 times in all.

if nargin < 2
    nSteps = 400;
end
nX = 5;
nU = 1;
nD = 2;
nY = 4;
T = 80;
L = 30;

classname = generate(nX,nU,nD,nY,T,L);
obj = feval(classname);
nRegenerations = 0;
mu0 = 1e-1;
maxIter = 500;
saveIter = -1;

s = RandStream('mt19937ar','Seed',0);
RandStream.setGlobalStream(s);

Ts = .1;
v = 1;
max_u = 1.5;
max_d = .5;
lambda_u = 1;
lambda_d = 1;
lambda_n = 1e3;
setParameters(obj,Ts,v,max_u,max_d,lambda_u,lambda_d,lambda_n);

xinit = [0;0;0;2+L*Ts*v;2];

t = 0;
history = struct('xinit',zeros(nX,nSteps),'u',zeros(nU,nSteps),'d',zeros(nD,nSteps),...
                 'nNoise',zeros(nY,nSteps),'J',nan(1,nSteps),'status',zeros(1,nSteps),...
                 'iter',nan(1,nSteps),'time',nan(1,nSteps));
uPast = [];
yPast = [];
first = true;
for k = 1:nSteps
    if size(yPast,2) < L
        % the example draws these numbers twice: once in out, once for the warm start
        out = struct('uFuture',zeros(nU,T),'d',zeros(nD,L+T),'J',NaN);
        rand(nX,1); rand(nX,T+L); randn(nU,T); randn(nD,T+L);
        x0Warm = [xinit(4:5);0;xinit(4:5)]+.01*rand(nX,1);
        x1Warm = [xinit(4:5);0;xinit(4:5)]+.01*rand(nX,T+L);
        uWarm = max_u/6*randn(nU,T);
        dWarm = max_d/6*randn(nD,T+L);
        status = 0;
    else
        setP_uPast(obj,uPast);
        setP_yPast(obj,yPast);
        setV_x0(obj,x0Warm);
        setV_x1(obj,x1Warm);
        setV_uFuture(obj,uWarm);
        setV_d(obj,dWarm);
        if first
            x0Start1 = x0Warm; x1Start1 = x1Warm; uStart1 = uWarm; dStart1 = dWarm;
            uPast1 = uPast; yPast1 = yPast;
        end
        [status,iter,time] = solve(obj,mu0,int32(maxIter),int32(saveIter));
        while status==4 && iter==1
            % as the example asks: recreate the solver, whose pivots TensCalc now chooses from the
            % Newton matrix it saved, and solve again
            nRegenerations = nRegenerations+1;
            fprintf('step %4d: regeneration %d of the solver\n',k,nRegenerations);
            if nRegenerations > 30
                error('too many regenerations of the solver');
            end
            clear obj
            classname = generate(nX,nU,nD,nY,T,L);
            obj = feval(classname);
            setParameters(obj,Ts,v,max_u,max_d,lambda_u,lambda_d,lambda_n);
            setP_uPast(obj,uPast);
            setP_yPast(obj,yPast);
            setV_x0(obj,x0Warm);
            setV_x1(obj,x1Warm);
            setV_uFuture(obj,uWarm);
            setV_d(obj,dWarm);
            [status,iter,time] = solve(obj,mu0,int32(maxIter),int32(saveIter));
        end
        history.status(k) = double(status);
        history.iter(k) = double(iter);
        history.time(k) = time;
        if status
            % re-use the results of the last optimization, as the example
            out.x(:,1) = [];
            out.uFuture(:,1) = [];
            out.d(:,1) = [];
        else
            out = getOutputs(obj);
        end
        if first
            uFuture1 = full(out.uFuture); d1 = full(out.d); x1 = full(out.x);
            J1 = out.J; iter1 = double(iter);
            first = false;
        end
        history.J(k) = out.J;
        fprintf('step %4d: status %d, %3d iterations, J = %.8g, u(1) = %.8g\n',...
                k,status,iter,out.J,out.uFuture(1));
        x0Warm = out.x0Warm;
        x1Warm = out.x1Warm;
        uWarm = full(out.uWarm);
        dWarm = full(out.dWarm);
    end
    u = out.uFuture(:,1);
    if k < L
        d = [max_d;0];
    else
        d = out.d(:,L+1);
    end
    history.xinit(:,k) = xinit;
    history.u(:,k) = u;
    history.d(:,k) = d;
    nn = .005*randn(nY,1);
    history.nNoise(:,k) = nn;
    [~,yout] = ode23(@(t,x)[v*cos(x(3,:));v*sin(x(3,:));u;d],[0,Ts],xinit);
    yPast = [yPast,yout(1,[1,2,4,5])'+nn];
    uPast = [uPast,u];
    yPast(:,1:end-L) = [];
    uPast(:,1:end-L) = [];
    xinit = yout(end,:)';
    t = t+Ts;
end
save(fullfile(folder,'mpcmhe_unicycle_tenscalc.mat'),'history','x0Start1','x1Start1',...
     'uStart1','dStart1','uPast1','yPast1','uFuture1','d1','x1','J1','iter1','nSteps','L',...
     'nRegenerations');

end

function classname = generate(nX,nU,nD,nY,T,L)
% The solver of the example (cmex2equilibriumLatentCS).
Tcalculus.clear();
Tvariable Ts [];
Tvariable x0 [nX,1];
Tvariable x1 [nX,L+T];
Tvariable uPast [nU,L];
Tvariable uFuture [nU,T];
Tvariable d [nD,L+T];
Tvariable yPast [nY,L];
Tvariable v [];
x = [x0,x1];
u = [uPast,uFuture];
dynamics = {x(:,2:end)==x(:,1:end-1)+Ts*[v*cos(x(3,1:end-1));v*sin(x(3,1:end-1));u;d]};
Tvariable max_u [];
Tvariable max_d [];
P1constraints = {uFuture.^2<=max_u^2};
P2constraints = {sum(d.^2,1)<=max_d^2};
Tvariable lambda_u [];
Tvariable lambda_d [];
Tvariable lambda_n [];
errFuture = x(1:2,end-T+1:end)-x(4:5,end-T+1:end);
Jerr2 = tsIntegral(sum(errFuture.^2,1),Ts);
Ju2 = tsIntegral(sum(uFuture.^2,1),Ts);
Jd2 = tsIntegral(sum(d.^2,1),Ts);
n = x([1,2,4,5],1:L)-yPast;
Jn2 = tsIntegral(sum(n.^2,1),Ts);
J = Jerr2+lambda_u*Ju2-lambda_d*Jd2-lambda_n*Jn2;
x0Warm = [x1(:,1)];
x1Warm = [x1(:,[2:end,end])];
uWarm = [uFuture(:,2:end),zeros(nU,1)];
dWarm = [d(:,2:end),zeros(nD,1)];
uWarm = max(uWarm,-.9*max_u);
uWarm = min(uWarm,+.9*max_u);
dWarm = max(dWarm,-.9*max_d/sqrt(2));
dWarm = min(dWarm,+.9*max_d/sqrt(2));
outputExpressions = struct('J',J,'Jerr2',Jerr2,'Ju2',Ju2,'Jd2',Jd2,'Jn2',Jn2,...
                           'uFuture',uFuture,'d',d,'n',n,'x',x,...
                           'x0Warm',x0Warm,'x1Warm',x1Warm,'uWarm',uWarm,'dWarm',dWarm);

% verbose level 2: below it, the C solver does not compile with clang >= 13
classname = cmex2equilibriumLatentCS('classname','tmp_mpcmhe_unicycle',...
                                     'P1objective',J,...
                                     'P2objective',-J,...
                                     'P1optimizationVariables',{uFuture},...
                                     'P1constraints',P1constraints,...
                                     'P2optimizationVariables',{x0,d},...
                                     'P2constraints',P2constraints,...
                                     'latentVariables',{x1},...
                                     'latentConstraints',dynamics,...
                                     'outputExpressions',outputExpressions,...
                                     'parameters',{Ts;v;uPast;yPast;max_u;max_d;...
                                                   lambda_u;lambda_d;lambda_n},...
                                     'gradTolerance',1e-7,...
                                     'equalTolerance',1e-8,...
                                     'desiredDualityGap',1e-5,...
                                     'scaleCost',0,...
                                     'muFactorConservative',.99,...
                                     'allowSave',true,...
                                     'solverVerboseLevel',2);
end

function setParameters(obj,Ts,v,max_u,max_d,lambda_u,lambda_d,lambda_n)
% The parameters that do not change along the closed loop.
    setP_Ts(obj,Ts);
    setP_v(obj,v);
    setP_max_u(obj,max_u);
    setP_max_d(obj,max_d);
    setP_lambda_u(obj,lambda_u);
    setP_lambda_d(obj,lambda_d);
    setP_lambda_n(obj,lambda_n);
end
