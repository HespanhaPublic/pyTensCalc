function mpcmhe_dcmotor_tenscalc(folder, nSteps)
% Reference results of TensCalc's examples/mpcmhe/mpcmhe_dcmotor.m, for examples/mpcmhe_dcmotor.py.
%
% The MATLAB example without its prompt and its plots: the same solver (cmex2equilibriumLatentCS,
% T = 60, L = 40, forward-Euler dynamics as latent constraints), the same data and cold start
% (seed 0), and nSteps steps of the MPC-MHE loop (500 in the example; the first L steps apply a
% zero control and only collect measurements). With TensCalc, FunParTools and CmexTools on
% MATLAB's path:
%
%    matlab -sd <folder> -batch "addpath('<repo>/benchmarks'); mpcmhe_dcmotor_tenscalc('.', 500)"
%
% The generated solver goes to the current folder. The history goes to
% folder/mpcmhe_dcmotor_tenscalc.mat: for each step, the state xinit, the applied control u, the
% cost J, the status, the number of iterations and the random disturbance and noise drawn
% (dNoise, nNoise); and the data and outputs of the first solve (uPast1, yPast1, uFuture1, d1, x1,
% J1, iter1).

if nargin < 2
    nSteps = 500;
end
nX = 2;
nU = 1;
nD = 1;
nY = 1;
T = 60;
L = 40;

Tcalculus.clear();
Tvariable Ts [];
Tvariable x0 [nX,1];
Tvariable x1 [nX,L+T];
Tvariable uPast [nU,L];
Tvariable uFuture [nU,T];
Tvariable d [nD,L+T];
Tvariable yPast [nY,L];
Tvariable p [];
Tvariable k [];
A = [0,1;0,p];
B = [0;k];
C = [1,0];
x = [x0,x1];
u = [uPast,uFuture];
dynamics = {x(:,2:end)==x(:,1:end-1)+Ts*(A*x(:,1:end-1)+B*(u+d))};
Tvariable max_u [nU,1];
Tvariable max_d [nD,1];
P1constraints = {
    uFuture>=repmat(-max_u,[1,T]);
    uFuture<=repmat(max_u,[1,T]);
                };
P2constraints = {
    d>=repmat(-max_d,[1,L+T]);
    d<=repmat(max_d,[1,L+T]);
                };
Tvariable ref [1,T];
Tvariable lambda_u [];
Tvariable lambda_d [];
Tvariable lambda_n [];
errFuture = x(1,end-T+1:end)-ref;
Jerr2 = tsIntegral(sum(errFuture.^2,1),Ts);
Ju2 = tsIntegral(sum(uFuture.^2,1),Ts);
Jd2 = tsIntegral(sum(d.^2,1),Ts);
n = C*x(:,1:L)-yPast;
Jn2 = tsIntegral(sum(n.^2,1),Ts);
J = Jerr2+lambda_u*Ju2-lambda_d*Jd2-lambda_n*Jn2;
x0Warm = [x1(:,1)];
x1Warm = [x1(:,[2:end,end])];
uWarm = [uFuture(:,2:end),zeros(nU,1)];
dWarm = [d(:,2:end),zeros(nD,1)];
uWarm = max(uWarm,repmat(-.95*max_u,[1,T]));
uWarm = min(uWarm,repmat(+.95*max_u,[1,T]));
% the example clips dWarm, of size [nD,L+T], with repmat(...,[1,T]) (an error of TensCalc)
dWarm = max(dWarm,repmat(-.95*max_d,[1,L+T]));
dWarm = min(dWarm,repmat(+.95*max_d,[1,L+T]));
outputExpressions = struct('J',J,'Jerr2',Jerr2,'Ju2',Ju2,'Jd2',Jd2,'Jn2',Jn2,...
                           'uFuture',uFuture,'d',d,'n',n,'x',x,'xEst',x1(:,L),'ref',ref,...
                           'x0Warm',x0Warm,'x1Warm',x1Warm,'uWarm',uWarm,'dWarm',dWarm);

% verbose level 2: below it, the C solver does not compile with clang >= 13
classname = cmex2equilibriumLatentCS('classname','tmp_mpcmhe_dcmotor',...
                                     'P1objective',J,...
                                     'P2objective',-J,...
                                     'P1optimizationVariables',{uFuture},...
                                     'P1constraints',P1constraints,...
                                     'P2optimizationVariables',{x0,d},...
                                     'P2constraints',P2constraints,...
                                     'latentVariables',{x1},...
                                     'latentConstraints',dynamics,...
                                     'outputExpressions',outputExpressions,...
                                     'parameters',{Ts;p;k;uPast;yPast;ref;max_u;max_d;...
                                                   lambda_u;lambda_d;lambda_n},...
                                     'scaleCost',0,...
                                     'scaleInequalities',false,...
                                     'allowSave',false,...
                                     'solverVerboseLevel',2);

obj = feval(classname);
mu0 = 1e-3;
maxIter = 100;
saveIter = -1;

s = RandStream('mt19937ar','Seed',0);
RandStream.setGlobalStream(s);

refFun = @(t)1*sign(sin(.5*t));
Ts = .05;
p = -2;
k = 1;
A = [0,1;0,p];
B = [0;k];
C = [1,0];
max_u = 5;
max_d = 10;
lambda_u = 1/50;
lambda_d = 50;
lambda_n = 5;
setP_Ts(obj,Ts);
setP_p(obj,p);
setP_k(obj,k);
setP_max_u(obj,max_u);
setP_max_d(obj,max_d);
setP_lambda_u(obj,lambda_u);
setP_lambda_d(obj,lambda_d);
setP_lambda_n(obj,lambda_n);

xinit = [.2;.2];
x0Warm = .01*rand(nX,1);
x1Warm = .01*rand(nX,T+L);
uWarm = .01*rand(nU,T);
dWarm = .01*rand(nD,T+L);

t = 0;
history = struct('xinit',zeros(nX,nSteps),'u',zeros(nU,nSteps),'J',nan(1,nSteps),...
                 'status',zeros(1,nSteps),'iter',nan(1,nSteps),'time',nan(1,nSteps),...
                 'dNoise',zeros(nD,nSteps),'nNoise',zeros(nY,nSteps));
uPast = [];
yPast = [];
first = true;
for step = 1:nSteps
    if size(yPast,2) < L
        uApplied = zeros(nU,1);
    else
        setP_ref(obj,refFun(t+(0:T-1)*Ts));
        setP_uPast(obj,uPast);
        setP_yPast(obj,yPast);
        setV_x0(obj,x0Warm);
        setV_x1(obj,x1Warm);
        setV_uFuture(obj,uWarm);
        setV_d(obj,dWarm);
        [status,iter,time] = solve(obj,mu0,int32(maxIter),int32(saveIter));
        out = getOutputs(obj);
        if first
            uPast1 = uPast; yPast1 = yPast;
            uFuture1 = full(out.uFuture); d1 = full(out.d); x1 = full(out.x);
            J1 = out.J; iter1 = double(iter);
            first = false;
        end
        history.J(step) = out.J;
        history.status(step) = double(status);
        history.iter(step) = double(iter);
        history.time(step) = time;
        fprintf('step %4d: status %d, %3d iterations, J = %.8g, u(1) = %.8g\n',...
                step,status,iter,out.J,out.uFuture(1));
        x0Warm = full(out.x0Warm);
        x1Warm = full(out.x1Warm);
        uWarm = full(out.uWarm);
        dWarm = full(out.dWarm);
        uApplied = out.uFuture(:,1);
    end
    history.xinit(:,step) = xinit;
    history.u(:,step) = uApplied;
    dn = .1*randn(nD,1);
    nn = .2*randn(nY,1);
    history.dNoise(:,step) = dn;
    history.nNoise(:,step) = nn;
    [~,yout] = ode23(@(t,x)A*x+B*(uApplied+dn),[0,Ts],xinit);
    yPast = [yPast,C*yout(1,:)'+nn];
    uPast = [uPast,uApplied];
    yPast(:,1:end-L) = [];
    uPast(:,1:end-L) = [];
    xinit = yout(end,:)';
    t = t+Ts;
end
save(fullfile(folder,'mpcmhe_dcmotor_tenscalc.mat'),'history','uPast1','yPast1','uFuture1',...
     'd1','x1','J1','iter1','nSteps','L');
end
