function out = imSuperResolve(varargin)
%IMSUPERRESOLVE 
%   out = imSuperResolve(img,targetSize) 
%   out = imSuperResolve(img,scale)      
%   示例：
%       I = imread('low.png');
%       J = imSuperResolve(I,[1920,1080]); 
%       imwrite(J,'high.png');
%：
%       'Sharpness',1.0   
%       'Kernel','bicubic' nearest/bilinear/bicubic/lanczos3
%       'UseGPU','auto'   auto|true|false
%       'TileSize',2048   
%
%   Author：kuaishengfg，2025

narginchk(2,Inf); 
%iptchecknargin(2,inf,nargin,mfilename);
in = varargin{1};
if isnumeric(varargin{2}) && numel(varargin{2})==1
    scale = varargin{2}; targetSize = [];
elseif isnumeric(varargin{2}) && numel(varargin{2})==2
    targetSize = varargin{2}; scale = [];
else
    error('第二个参数必须为倍率或[targetH,targetW]');
end

S = struct( ...
    'Sharpness',1.0, ...
    'Kernel','bicubic', ...
    'UseGPU','auto', ...
    'TileSize',2048);
%S = vararginParser(S,varargin(3:end));
%% 名-值对解析
remArgs = varargin(3:end);
if mod(numel(remArgs),2)~=0
    error('名-值对必须成对出现');
end
for k = 1:2:numel(remArgs)
    key = remArgs{k};
    val = remArgs{k+1};
    if isfield(S,key)
        S.(key) = val;
    else
        warning('忽略未知参数 "%s"',key);
    end
end
%% 读入并预处理
if ischar(in) || isstring(in)
    in = imread(in);
end
in = im2single(in); 
[h,w,~] = size(in);
if ~isempty(targetSize)
    scale = max(targetSize(1)/h, targetSize(2)/w);
end
%% GPU 检测
wantGPU = strcmp(S.UseGPU,'true') || (strcmp(S.UseGPU,'auto') && gpuDeviceCount>0);
if wantGPU && gpuDeviceCount==0
    warning('未检测到可用GPU，自动退回CPU');
    wantGPU = false;
end
if wantGPU
    g = gpuDevice(1); reset(g);
end
%% 主流程
if max([h w])*scale <= S.TileSize
    out = coreSR(in,scale,S,wantGPU);
else

    out = tiledSR(in,scale,S,wantGPU);
end
%% 后处理
if ~isempty(targetSize)
    out = imresize(out,targetSize,'lanczos3','Antialiasing',false);
end
end
%% ---------- 子函数 ----------
function out = coreSR(im,scale,S,useGPU)
if useGPU, im = gpuArray(im); end
% 1. 插值
switch lower(S.Kernel)
    case 'nearest'
        out = interp2gpu(im,scale,'nearest');
    case 'bilinear'
        out = interp2gpu(im,scale,'bilinear');
    case 'bicubic'
        out = interp2gpu(im,scale,'bicubic');
    case 'lanczos3'
        out = interp2gpu(im,scale,'lanczos3');
    otherwise
        error('未知核');
end
% 2. 频域锐化
alpha = S.Sharpness;
sigma = 0.5/scale; 
out = sharpenFreq(out,alpha,sigma,useGPU);
% 3. USM
out = usm(out,0.5,1.0,useGPU);
if useGPU, out = gather(out); end
end
%% 简单 GPU/CPU 通用插值封装
function out = interp2gpu(im,s,method)
if exist('gpuArray','file') && isa(im,'gpuArray')
    out = imresize(im,s,method,'Antialiasing',false);
else
    out = imresize(im,s,method,'Antialiasing',false);
end
end
%% 频域锐化
function im = sharpenFreq(im,alpha,sigma,useGPU)
if useGPU
    im = imresize(im,1,'lanczos3'); 
    [H,W,~] = size(im);
    [u,v] = meshgrid( ...
        gpuArray.linspace(-1,1,H), ...
        gpuArray.linspace(-1,1,W));
else
    [H,W,~] = size(im);
    [u,v] = meshgrid(linspace(-1,1,H),linspace(-1,1,W));
end
r2 = u.^2+v.^2;
Hf = 1 + alpha.*(1 - exp(-r2/(2*sigma^2)));
% Wiener 
F = fft2(im);
P = abs(F).^2;
K = mean2(P)*0.01; 
G = Hf .* (P./(P+K));
im = real(ifft2( G.*F ));
end
%% USM
function im = usm(im,beta,radius,useGPU)
if useGPU
    g = imgaussfilt(im,radius,'FilterDomain','frequency');
else
    g = imgaussfilt(im,radius);
end
im = im + beta*(im - g);
end
%% 分块拼接
function out = tiledSR(im,scale,S,useGPU)
[h,w,c] = size(im);
ts = S.TileSize;
overlap = ts/4;
outH = round(h*scale); outW = round(w*scale);
out = zeros([outH,outW,c],'single');
wgt = zeros([outH,outW,c],'single');
y = 1;
while y <= h
    x = 1;
    while x <= w
        % 计算块
        y2 = min(y+ts-1,h); x2 = min(x+ts-1,w);
        blk = im(y:y2,x:x2,:);
        % 放大
        blkUp = coreSR(blk,scale,S,useGPU);
        % 权重叠加
        ry = round((y-1)*scale)+1; rx = round((x-1)*scale)+1;
        ry2 = ry+size(blkUp,1)-1; rx2 = rx+size(blkUp,2)-1;
        w = min(1,(linspace(0,1,size(blkUp,2))').*(linspace(0,1,size(blkUp,1))));
        w = w.*w'; w = repmat(w,[1,1,c]);
        out(ry:ry2,rx:rx2,:) = out(ry:ry2,rx:rx2,:) + blkUp.*w;
        wgt(ry:ry2,rx:rx2,:) = wgt(ry:ry2,rx:rx2,:) + w;
        x = x + ts - overlap;
    end
    y = y + ts - overlap;
end
out = out./max(wgt,1e-6);
end
%% 名值对解析
function S = vararginParser(S,varargin)
for i=1:2:numel(varargin)
    key = varargin{i}; val = varargin{i+1};
    if isfield(S,key)
        S.(key) = val;
    else
        warning('忽略未知参数 %s',key);
    end
end
end