#@N1: Degree of Bernstein polynomial basis.
#@QYOtr: Distributional response on a grid, n * m matrix.
#@QxOtr: Distributional covariate on a grid, n * m matrix.
#@ztr: Scalar predictor: n*Q matrix, Q<=3 in current implementation,(scaled to [0,1])
#P: Equispaced grid of quantile levels.
cv.DOD.con<-function(N1,QYOtr,QxOtr,ztr,P){
  nt=ntr<-nrow(QYOtr)
  library(caret)
  set.seed(1)
  find<-createFolds(y=c(1:nt), k = 5, list = FALSE, returnTrain = FALSE)
  Q<-ncol(ztr)
  if(Q>3)
  {return(cat("\n*** Error, number of scalar allowed <= 3 ***\n\n"))}
  ##add Q==2 AND Q==3 piece 
  if(Q==1){
  cvscore<-c()
  for (v in 1:5)
  {tempind=which(find==v)
  nte1<-length(tempind)
  ntr1<-nt-nte1
  
  p<-P
  m<-length(p)
  
  X1 <- NULL
  for(k in 0:N1){
    X1 <- cbind(X1, dbeta(p, shape1=(k+1), shape2=N1-k+1))
  }
  Btr<-NULL
  for(i in 1:ntr1)
  {Btr<-rbind(Btr,X1)}
  
  Bte<-NULL
  for(i in 1:nte1)
  {Bte<-rbind(Bte,X1)}
  
  B1<-list()
  for(i in 1:ntr)
  {B1[[i]]<-matrix(0,m,ncol(X1))
  for(k in 1:m){
    B1[[i]][k,]<-ztr[i]*X1[k,]
  }
  }
  B1tr<-B1[-tempind]
  B1te<-B1[tempind]
  GrandB1tr<-Reduce(rbind,B1tr)
  GrandB1te<-Reduce(rbind,B1te)
  
  #QxOtr1<-QxOtr[-tempind,]
  #QxOte1<-QxOtr[tempind,]
  Qxvec<-as.vector(t(QxOtr))#scaled h(Qix(p))
  m1<-min(Qxvec)          ##may need theoratical bounds..or larger bounds here
  m2<-max(Qxvec)
  QXOtr<-(QxOtr-m1)/(m2-m1)
  
  
  B2<-list()
  for(i in 1:ntr)
  {B2[[i]]<-matrix(0,m,ncol(X1))
  X1temp <- NULL
  for(r in 0:N1){
    X1temp <- cbind(X1temp, dbeta(QXOtr[i,], shape1=(r+1), shape2=N1-r+1))
  }
  B2[[i]]<-X1temp
  }
  B2tr<-B2[-tempind]
  B2te<-B2[tempind]
  GrandB2tr<-Reduce(rbind,B2tr)
  GrandB2te<-Reduce(rbind,B2te)
  
  
  #B2cent<-Reduce("+", B2) / length(B2)
  
  #B2_c<-list()
  #for(i in 1:n)
  #{B2_c[[i]]<-B2[[i]]-B2cent
  #}
  
  #GrandB2<-Reduce(rbind,B2_c)
  
  GrandB2tr<- GrandB2tr[,-1] #dropping the first basis
  GrandB2te<- GrandB2te[,-1] #
  
  Yvectr<-as.vector(t(QYOtr[-tempind,]))
  Yvecte<-as.vector(t(QYOtr[tempind,]))
  
  library(restriktor)
  glmod<-lm(Yvectr~-1+Btr+GrandB1tr+GrandB2tr)
  summary(glmod)
  
  A1<-matrix(0,nrow=N1,ncol=(N1+1),byrow = TRUE)
  for(i in 1:(N1))
  {A1[i,i]=-1
  A1[i,(i+1)]=1}
  
  A1star<-matrix(0,nrow=(N1-1),ncol=(N1),byrow = TRUE)
  for(i in 1:(N1-1))
  {A1star[i,i]=-1
  A1star[i,(i+1)]=1}
  start<-(3*N1-1)
  end<- ((N1+1)*3)-1  
  
  A<-matrix(0,nrow=start,ncol=((N1+1)*3)-1)
  
  
  A[1:N1,1:(N1+1)]<-A1
  
  A[(N1+1): (2*N1), 1:(N1+1)]<-A1
  A[(N1+1): (2*N1), ((N1+1)+1):(2*(N1+1))]<-A1
  A[(2*N1+1): (start), (2*(N1+1)+1):(end)]<-A1star
  
  
  b=rep(0,start)
  library(restriktor)
  fit.con <- restriktor(glmod, constraints = A,rhs=b,neq=0)
  
  betares<- coef(fit.con)
  Xtemat<-cbind(Bte,GrandB1te,GrandB2te)
  Yvectepred<-as.numeric(Xtemat%*%betares)
  cvscore[v]<- mean((Yvectepred-Yvecte)^2)  
  }
  cverror<-mean(cvscore)
  return(cverror)}
  
  ####Q=2 case###
  
  if(Q==2){
    cvscore<-c()
    for (v in 1:5)
    {tempind=which(find==v)
    nte1<-length(tempind)
    ntr1<-nt-nte1
    
    p<-P
    m<-length(p)
    
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(p, shape1=(k+1), shape2=N1-k+1))
    }
    Btr<-NULL
    for(i in 1:ntr1)
    {Btr<-rbind(Btr,X1)}
    
    Bte<-NULL
    for(i in 1:nte1)
    {Bte<-rbind(Bte,X1)}
    
    B1<-list()
    for(i in 1:ntr)
    {B1[[i]]<-matrix(0,m,ncol(X1))
    for(k in 1:m){
      B1[[i]][k,]<-ztr[i,1]*X1[k,]
    }
    }
    B1tr<-B1[-tempind]
    B1te<-B1[tempind]
    GrandB1tr<-Reduce(rbind,B1tr)
    GrandB1te<-Reduce(rbind,B1te)
    
    B2<-list()
    for(i in 1:ntr)
    {B2[[i]]<-matrix(0,m,ncol(X1))
    for(k in 1:m){
      B2[[i]][k,]<-ztr[i,2]*X1[k,]
    }
    }
    B2tr<-B2[-tempind]
    B2te<-B2[tempind]
    GrandB2tr<-Reduce(rbind,B2tr)
    GrandB2te<-Reduce(rbind,B2te)
    
    #QxOtr1<-QxOtr[-tempind,]
    #QxOte1<-QxOtr[tempind,]
    Qxvec<-as.vector(t(QxOtr))#scaled h(Qix(p))
    m1<-min(Qxvec)          ##may need theoratical bounds..or larger bounds here
    m2<-max(Qxvec)
    QXOtr<-(QxOtr-m1)/(m2-m1)
    
    
    B3<-list()
    for(i in 1:ntr)
    {B3[[i]]<-matrix(0,m,ncol(X1))
    X1temp <- NULL
    for(r in 0:N1){
      X1temp <- cbind(X1temp, dbeta(QXOtr[i,], shape1=(r+1), shape2=N1-r+1))
    }
    B3[[i]]<-X1temp
    }
    B3tr<-B3[-tempind]
    B3te<-B3[tempind]
    GrandB3tr<-Reduce(rbind,B3tr)
    GrandB3te<-Reduce(rbind,B3te)
    
    
    #B2cent<-Reduce("+", B2) / length(B2)
    
    #B2_c<-list()
    #for(i in 1:n)
    #{B2_c[[i]]<-B2[[i]]-B2cent
    #}
    
    #GrandB2<-Reduce(rbind,B2_c)
    
    GrandB3tr<- GrandB3tr[,-1] #dropping the first basis
    GrandB3te<- GrandB3te[,-1] #
    
    Yvectr<-as.vector(t(QYOtr[-tempind,]))
    Yvecte<-as.vector(t(QYOtr[tempind,]))
    
    library(restriktor)
    glmod<-lm(Yvectr~-1+Btr+GrandB1tr+GrandB2tr+GrandB3tr)
    summary(glmod)
    
    A1<-matrix(0,nrow=N1,ncol=(N1+1),byrow = TRUE)
    for(i in 1:(N1))
    {A1[i,i]=-1
    A1[i,(i+1)]=1}
    
    A1star<-matrix(0,nrow=(N1-1),ncol=(N1),byrow = TRUE)
    for(i in 1:(N1-1))
    {A1star[i,i]=-1
    A1star[i,(i+1)]=1}
    
    endcol=4*(N1+1)-1
    endrow=5*N1-1
    
    A<-matrix(0,nrow=endrow,ncol=endcol)
    
    
    A[1:N1,1:(N1+1)]<-A1
    
    A[(N1+1): (2*N1), 1:(N1+1)]<-A1
    A[(N1+1): (2*N1), ((N1+1)+1):(2*(N1+1))]<-A1
    
    A[(2*N1+1): (3*N1), 1:(N1+1)]<-A1
    A[(2*N1+1): (3*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
    
    
    A[(3*N1+1): (4*N1), 1:(N1+1)]<-A1
    A[(3*N1+1): (4*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
    A[(3*N1+1): (4*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
    
    A[(4*N1+1): (endrow), (3*(N1+1)+1):(endcol)]<-A1star
    
    b=rep(0,endrow)
    library(restriktor)
    fit.con <- restriktor(glmod, constraints = A,rhs=b,neq=0)
    
    betares<- coef(fit.con)
    Xtemat<-cbind(Bte,GrandB1te,GrandB2te,GrandB3te)
    Yvectepred<-as.numeric(Xtemat%*%betares)
    cvscore[v]<- mean((Yvectepred-Yvecte)^2)  
    }
    cverror<-mean(cvscore)
    return(cverror)}
  
  ###Q==3 case########
  if(Q==3){
    cvscore<-c()
    for (v in 1:5)
    {tempind=which(find==v)
    nte1<-length(tempind)
    ntr1<-nt-nte1
    
    p<-P
    m<-length(p)
    
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(p, shape1=(k+1), shape2=N1-k+1))
    }
    Btr<-NULL
    for(i in 1:ntr1)
    {Btr<-rbind(Btr,X1)}
    
    Bte<-NULL
    for(i in 1:nte1)
    {Bte<-rbind(Bte,X1)}
    
    B1<-list()
    for(i in 1:ntr)
    {B1[[i]]<-matrix(0,m,ncol(X1))
    for(k in 1:m){
      B1[[i]][k,]<-ztr[i,1]*X1[k,]
    }
    }
    B1tr<-B1[-tempind]
    B1te<-B1[tempind]
    GrandB1tr<-Reduce(rbind,B1tr)
    GrandB1te<-Reduce(rbind,B1te)
    
    
    B2<-list()
    for(i in 1:ntr)
    {B2[[i]]<-matrix(0,m,ncol(X1))
    for(k in 1:m){
      B2[[i]][k,]<-ztr[i,2]*X1[k,]
    }
    }
    B2tr<-B2[-tempind]
    B2te<-B2[tempind]
    GrandB2tr<-Reduce(rbind,B2tr)
    GrandB2te<-Reduce(rbind,B2te)
    
    
    B3<-list()
    for(i in 1:ntr)
    {B3[[i]]<-matrix(0,m,ncol(X1))
    for(k in 1:m){
      B3[[i]][k,]<-ztr[i,3]*X1[k,]
    }
    }
    B3tr<-B3[-tempind]
    B3te<-B3[tempind]
    GrandB3tr<-Reduce(rbind,B3tr)
    GrandB3te<-Reduce(rbind,B3te)
    
    Qxvec<-as.vector(t(QxOtr))#scaled h(Qix(p))
    m1<-min(Qxvec)          ##may need theoratical bounds
    m2<-max(Qxvec)
    QXOtr<-(QxOtr-m1)/(m2-m1)
    
    B4<-list()
    for(i in 1:ntr)
    {B4[[i]]<-matrix(0,m,ncol(X1))
    X1temp <- NULL
    for(r in 0:N1){
      X1temp <- cbind(X1temp, dbeta(QXOtr[i,], shape1=(r+1), shape2=N1-r+1))
    }
    B4[[i]]<-X1temp
    }
    B4tr<-B4[-tempind]
    B4te<-B4[tempind]
    GrandB4tr<-Reduce(rbind,B4tr)
    GrandB4te<-Reduce(rbind,B4te)
    
    GrandB4tr<- GrandB4tr[,-1] #dropping the first basis
    GrandB4te<- GrandB4te[,-1] #
    
    Yvectr<-as.vector(t(QYOtr[-tempind,]))
    Yvecte<-as.vector(t(QYOtr[tempind,]))
    
    library(restriktor)
    glmod<-lm(Yvectr~-1+Btr+GrandB1tr+GrandB2tr+GrandB3tr+GrandB4tr)
    summary(glmod)
    
    A1<-matrix(0,nrow=N1,ncol=(N1+1),byrow = TRUE)
    for(i in 1:(N1))
    {A1[i,i]=-1
    A1[i,(i+1)]=1}
    
    A1star<-matrix(0,nrow=(N1-1),ncol=(N1),byrow = TRUE)
    for(i in 1:(N1-1))
    {A1star[i,i]=-1
    A1star[i,(i+1)]=1}
    
    endcol=5*(N1+1)-1
    endrow=9*N1-1
    
    A<-matrix(0,nrow=endrow,ncol=endcol)
    A[1:N1,1:(N1+1)]<-A1
    
    A[(N1+1): (2*N1), 1:(N1+1)]<-A1
    A[(N1+1): (2*N1), ((N1+1)+1):(2*(N1+1))]<-A1
    
    A[(2*N1+1): (3*N1), 1:(N1+1)]<-A1
    A[(2*N1+1): (3*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
    
    A[(3*N1+1): (4*N1), 1:(N1+1)]<-A1
    A[(3*N1+1): (4*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
    
    A[(4*N1+1): (5*N1), 1:(N1+1)]<-A1
    A[(4*N1+1): (5*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
    A[(4*N1+1): (5*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
    
    A[(5*N1+1): (6*N1), 1:(N1+1)]<-A1
    A[(5*N1+1): (6*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
    A[(5*N1+1): (6*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
    
    A[(6*N1+1): (7*N1), 1:(N1+1)]<-A1
    A[(6*N1+1): (7*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
    A[(6*N1+1): (7*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
    
    A[(7*N1+1): (8*N1), 1:(N1+1)]<-A1
    A[(7*N1+1): (8*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
    A[(7*N1+1): (8*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
    A[(7*N1+1): (8*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
    A[(8*N1+1): (endrow), (4*(N1+1)+1):(endcol)]<-A1star
    b=rep(0,endrow)
    library(restriktor)
    fit.con <- restriktor(glmod, constraints = A,rhs=b,neq=0)
    
    betares<- coef(fit.con)
    Xtemat<-cbind(Bte,GrandB1te,GrandB2te,GrandB3te,GrandB4te)
    Yvectepred<-as.numeric(Xtemat%*%betares)
    cvscore[v]<- mean((Yvectepred-Yvecte)^2)  
    }
    cverror<-mean(cvscore)
    return(cverror)}
  }

#start from here
########Function for estimation in the DOR model.############
#@N1: Degree of Bernstein polynomial basis.
#@df : a dataframe with 4 components
#1. id: id of the subject (1:n)
#2. @QYOtr: Distributional response on a grid, n * m matrix.
#3. @QxOtr: Distributional covariate on a grid, n * m matrix.
#4. @ztr: Scalar predictor matrix, n*Q dimension, Q<=3 in current implementation (scaled to [0,1])
#P: Equispaced grid of quantile levels.
DOR.est<-function(N1,df,P)
{ndf<-nrow(df)
ntr<-nrow(df$QYOtr)
ztr<-df$ztr
QYOtr<-df$QYOtr
QxOtr<-df$QxOtr
Yvec<-as.vector(t(QYOtr))
p<-P
m<-length(p)

Q<-ncol(ztr)
if(Q>3)
{return(cat("\n*** Error, number of scalar allowed less than 3 ***\n\n"))}

if(Q==1){

X1 <- NULL
for(k in 0:N1){
  X1 <- cbind(X1, dbeta(p, shape1=(k+1), shape2=N1-k+1))
}
B<-NULL
for(i in 1:ntr)
{B<-rbind(B,X1)}


B1<-list()
for(i in 1:ntr)
{B1[[i]]<-matrix(0,m,ncol(B))
for(k in 1:m){
  B1[[i]][k,]<-ztr[i,1]*X1[k,]
}
}
GrandB1<-Reduce(rbind,B1)

Qxvec<-as.vector(t(QxOtr))
m1<-min(Qxvec)          
m2<-max(Qxvec)
QXOtr<-(QxOtr-m1)/(m2-m1) #scaling to [0,1]


B2<-list()
for(i in 1:ntr)
{B2[[i]]<-matrix(0,m,ncol(B))
X1temp <- NULL
for(r in 0:N1){
  X1temp <- cbind(X1temp, dbeta(QXOtr[i,], shape1=(r+1), shape2=N1-r+1))
}
B2[[i]]<-X1temp
}
GrandB2<-Reduce(rbind,B2)
GrandB2<- GrandB2[,-1] #dropping the first basis

library(restriktor)
glmod<-lm(Yvec~-1+B+GrandB1+GrandB2)
summary(glmod)

A1<-matrix(0,nrow=N1,ncol=(N1+1),byrow = TRUE)
for(i in 1:(N1))
{A1[i,i]=-1
A1[i,(i+1)]=1}

A1star<-matrix(0,nrow=(N1-1),ncol=(N1),byrow = TRUE)
for(i in 1:(N1-1))
{A1star[i,i]=-1
A1star[i,(i+1)]=1}

start<-(3*N1-1)
end<- ((N1+1)*3)-1  

A<-matrix(0,nrow=start,ncol=((N1+1)*3)-1)


A[1:N1,1:(N1+1)]<-A1

A[(N1+1): (2*N1), 1:(N1+1)]<-A1
A[(N1+1): (2*N1), ((N1+1)+1):(2*(N1+1))]<-A1
A[(2*N1+1): (start), (2*(N1+1)+1):(end)]<-A1star


b=rep(0,start)
library(restriktor)
fit.con <- restriktor(glmod, constraints = A,rhs=b,neq=0)
betares<- coef(fit.con)
betaresun<-coef(glmod)
Xtrmat<-cbind(B,GrandB1,GrandB2)
Omegahat<-(t(Xtrmat)%*%Xtrmat)*(1/ndf)
QYpredvec<-Xtrmat%*%betares
QYpred<-matrix(QYpredvec,ndf,m,byrow = TRUE)
resmatfit<-QYOtr-QYpred
########################################
residvec<-glmod$residuals
resmat<-matrix(residvec,ndf,m,byrow = TRUE)
library(refund)
fpca1<-fpca.sc(resmat,center = TRUE,argvals=p,pve=0.99,var=TRUE)
if(length(fpca1$evalues)>1)
{sigmat<-fpca1$efunctions%*%diag(fpca1$evalues)%*%t(fpca1$efunctions) + fpca1$sigma2*diag(m)}
if(length(fpca1$evalues)==1)
{sigmat<-fpca1$evalues*fpca1$efunctions%*%t(fpca1$efunctions) + fpca1$sigma2*diag(m)}
llist<-replicate(ndf,sigmat,simplify = FALSE)
library(Matrix)
Sigmat<-bdiag(llist)
##############################################
D<-solve(t(Xtrmat)%*%Xtrmat)
B<-t(Xtrmat)%*%Sigmat%*%Xtrmat
sigmahat_ur<-D%*%B%*%D
L_omega<-(chol(Omegahat)) #no transpose req #corrected version Feb-March 2023
##############################
beta0est<-function(x){
  
  n<-length(x)
  X1 <- NULL
  for(k in 0:N1){
    X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
  }
  pred<-as.numeric(X1%*%betares[1:(N1+1)])
  pred
}
beta0p <- beta0est(p) #identifiable upto constant
beta1est<-function(x){
  
  n<-length(x)
  X1 <- NULL
  for(k in 0:N1){
    X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
  }
  a<-(N1+1)+1
  b<-  2*(N1+1)
  pred<-as.numeric(X1%*%betares[a:b])
  pred
}
beta1p <- beta1est(p)


########projection based band sample generation###############
library(MASS)
zgen<-function(...)
{betacan_ur<-mvrnorm(n=1,mu=betaresun,Sigma=sigmahat_ur)
Ystar<-as.numeric(L_omega%*%(betacan_ur))
Xstar<-L_omega
library(quadprog)
#ATb> b0.
Dmat = t(Xstar) %*% Xstar
Amat = t(A) 
bvec = b
dvec = t(Xstar) %*% Ystar
out<-solve.QP(Dmat = Dmat, dvec = dvec, Amat = Amat, bvec = bvec, meq = 0, factorized = F)
betaproj<-out$solution #out$solution
betaproj  
}
betagenmat<-sapply(1:2000,zgen)
betagenmat<-t(betagenmat)


B=nrow(betagenmat)
bootmat1est<-matrix(0,B,m)
for (i in 1:B){
  betarestemp<-betagenmat[i,]
  beta1estboot<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    c<-(N1+1)+1
    d<-  2*(N1+1)
    pred<-as.numeric(X1%*%betarestemp[c:d])
    pred
  }
  zbernboot <- beta1estboot(p)
  bootmat1est[i,]<-zbernboot
}

varB1<-apply(bootmat1est,2,var)

un <- rep(NA, B) 
for(j in 1:B){
  un[j] <- max(abs((bootmat1est[j,] - beta1p)/sqrt(varB1)))
}
qn1<- quantile(un, 0.95)
lb1<-beta1p-qn1*sqrt(varB1)
ub1<- beta1p+qn1*sqrt(varB1)
###calculate p-value for global test#######
als<-seq(0,1,by=0.000001)
for(j in 1:length(als))
{
  qn1<- quantile(un, (1-als[j]))
  lbtemp<-beta1p-qn1*sqrt(varB1)
  ubtemp<- beta1p+qn1*sqrt(varB1)
  cover0<-prod((0<=ubtemp)*(0>=lbtemp))
  if(cover0==0){break}
}
pvalue_beta1<-als[j]  

#plot(p,beta1p,col=1,type="l",ylab="beta1(p)",main="scalar effect",cex.lab=1.2,ylim=c(0,1.2))
#lines(p,Beta1(p),col="green")
#abline(h=0)
#lines(p,lb1,lty=2)
#lines(p,ub1,lty=2)

############h function######## identifiable upto additive constant
hest<-function(x){
  
  n<-length(x)
  X1 <- NULL
  for(k in 0:N1){
    X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
  }
  X1<-X1[,-1]
  pp1<-2*(N1+1)+1
  pp2<-length(betares) 
  pred<-as.numeric(X1%*%betares[pp1:pp2])
  pred
}
hestp <- hest(p)
#x<-p*(m2-m1)+m1
#plot(x,hestp,col=1,type="l",xlab="x",ylab="h(x)",main="h(x)",cex.lab=#1.2)
#abline(h=0)
#lines(x,h(x),col="green")

QxOtr<-df$QxOtr
QXObarorig<-colMeans(QxOtr)
#addfun1<-h(QXObarorig)
#trueadd<-Beta0(p)+addfun1   ##additive effect \gamma(p)
#plot(p,trueadd,col='green',type="l",main="beta0(p)+(h(Q_xb(p))")
#QXOtr<-res$QXOtr
QXObar<-colMeans(QXOtr)
Ehvec<-hest(QXObar)
gammaest=beta0p+Ehvec 
#lines(p,gammaest,lty=2)

###CB for gamma##########
bootmatgammaest<-matrix(0,B,m)
for (i in 1:B){
  betarestemp<-betagenmat[i,]
  hestboot<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    X1<-X1[,-1]
    a<-2*(N1+1)+1
    b<-length(betarestemp) 
    pred<-as.numeric(X1%*%betarestemp[a:b])
    pred
  }
  
  beta1estboot<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    pred<-as.numeric(X1%*%betarestemp[1:(N1+1)])
    pred
  }
  b0estboot <- beta1estboot(p)
  Ehvecboot<-hestboot(QXObar)
  gammaestboot=b0estboot+Ehvecboot ###this is the additive effect gamma(p)
  bootmatgammaest[i,]<-gammaestboot
  }
##########################################################

varG1<-apply(bootmatgammaest,2,var)
un <- rep(NA, B) 
for(j in 1:B){
  un[j] <- max(abs((bootmatgammaest[j,] - gammaest)/sqrt(varG1)))
}
qn2<- quantile(un, 0.95)
lbgamma<-gammaest-qn2*sqrt(varG1)
ubgamma<- gammaest+qn2*sqrt(varG1)


###calculate p-value for global test#######
als<-seq(0,1,by=0.000001)
for(j in 1:length(als))
{
  qn1<- quantile(un, (1-als[j]))
  lbtemp<-gammaest-qn1*sqrt(varG1)
  ubtemp<- gammaest+qn1*sqrt(varG1)
  cover0<-prod((0<=ubtemp)*(0>=lbtemp))
  if(cover0==0){break}
}
pvalue_gamma<-als[j]  

###return bands for beta0 and h still?
bootmat0est<-matrix(0,B,m)
for (i in 1:B){
  betarestemp<-betagenmat[i,]
  beta0estboot<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    c<-1
    d<-  1*(N1+1)
    pred<-as.numeric(X1%*%betarestemp[c:d])
    pred
  }
  zbernboot <- beta0estboot(p)
  bootmat0est[i,]<-zbernboot
}

varB0<-apply(bootmat0est,2,var)

un <- rep(NA, B) 
for(j in 1:B){
  un[j] <- max(abs((bootmat0est[j,] - beta0p)/sqrt(varB0)))
}
qn0<- quantile(un, 0.95)
lb0<-beta0p-qn0*sqrt(varB0)
ub0<- beta0p+qn0*sqrt(varB0)

###calculate p-value for global test#######
als<-seq(0,1,by=0.000001)
for(j in 1:length(als))
{
  qn1<- quantile(un, (1-als[j]))
  lbtemp<-beta0p-qn1*sqrt(varB0)
  ubtemp<- beta0p+qn1*sqrt(varB0)
  cover0<-prod((0<=ubtemp)*(0>=lbtemp))
  if(cover0==0){break}
}
pvalue_beta0<-als[j]  #0

#####h function cb, h(0)=0##########
###return bands for beta0 and h still?
bootmathest<-matrix(0,B,m)
for (i in 1:B){
  betarestemp<-betagenmat[i,]
  hestboot<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    X1<-X1[,-1]
    c<-2*(N1+1)+1
    d<-length(betarestemp) 
    pred<-as.numeric(X1%*%betarestemp[c:d])
    pred
  }
  zbernboot <- hestboot(p)
  bootmathest[i,]<-zbernboot
}

varh<-apply(bootmathest,2,var)

un <- rep(NA, B) 
for(j in 1:B){
  un[j] <- max(abs((bootmathest[j,-1] - hestp[-1])/sqrt(varh[-1])))
}
qnh<- quantile(un, 0.95)
lbh<-hestp-qnh*sqrt(varh)
ubh<- hestp+qnh*sqrt(varh)

als<-seq(0,1,by=0.000001)
for(j in 1:length(als))
{
  qn1<- quantile(un,(1-als[j]))
  lbtemp<-hestp-qn1*sqrt(varh)
  lbtemp<- hestp+qn1*sqrt(varh)
  cover0<-prod((0<=ubtemp)*(0>=lbtemp))
  if(cover0==0){break}
}
pvalue_h<-als[j] #0
x<-p*(m2-m1)+m1
#plot(x,hestp,col=1,type="l",xlab="x",ylab="h(x)",main="h(x)",cex.lab=1.2)
#abline(h=0)
#lines(x,h(x),col="green")
#lines(x,lbh,col="green",lty=2)
#lines(x,ubh,col="green",lty=2)
#######################################################  
result<-list(beta0p=beta0p,beta1p=beta1p,lb1=lb1,ub1=ub1,lb0=lb0,ub0=ub0,gammaest=gammaest,lbgamma=lbgamma,ubgamma=ubgamma,hestp=hestp,lbh=lbh,ubh=ubh,xh=x,m1=m1,m2=m2,pvalue_beta0=pvalue_beta0,pvalue_beta1=pvalue_beta1,pvalue_h=pvalue_h,pvalue_gamma=pvalue_gamma,resmatfit=resmatfit,betares=betares)
return(result)
}
##Q=2###

if(Q==2){
  
  X1 <- NULL
  for(k in 0:N1){
    X1 <- cbind(X1, dbeta(p, shape1=(k+1), shape2=N1-k+1))
  }
  B<-NULL
  for(i in 1:ntr)
  {B<-rbind(B,X1)}
  
  
  B1<-list()
  for(i in 1:ntr)
  {B1[[i]]<-matrix(0,m,ncol(B))
  for(k in 1:m){
    B1[[i]][k,]<-ztr[i,1]*X1[k,]
  }
  }
  GrandB1<-Reduce(rbind,B1)
  
  B2<-list()
  for(i in 1:ntr)
  {B2[[i]]<-matrix(0,m,ncol(B))
  for(k in 1:m){
    B2[[i]][k,]<-ztr[i,2]*X1[k,]
  }
  }
  GrandB2<-Reduce(rbind,B2)
  
  Qxvec<-as.vector(t(QxOtr))
  m1<-min(Qxvec)          
  m2<-max(Qxvec)
  QXOtr<-(QxOtr-m1)/(m2-m1) #scaling to [0,1]
  
  
  B3<-list()
  for(i in 1:ntr)
  {B3[[i]]<-matrix(0,m,ncol(B))
  X1temp <- NULL
  for(r in 0:N1){
    X1temp <- cbind(X1temp, dbeta(QXOtr[i,], shape1=(r+1), shape2=N1-r+1))
  }
  B3[[i]]<-X1temp
  }
  GrandB3<-Reduce(rbind,B3)
  GrandB3<- GrandB3[,-1] #dropping the first basis
  
  library(restriktor)
  glmod<-lm(Yvec~-1+B+GrandB1+GrandB2+GrandB3)
  summary(glmod)
  
  A1<-matrix(0,nrow=N1,ncol=(N1+1),byrow = TRUE)
  for(i in 1:(N1))
  {A1[i,i]=-1
  A1[i,(i+1)]=1}
  
  A1star<-matrix(0,nrow=(N1-1),ncol=(N1),byrow = TRUE)
  for(i in 1:(N1-1))
  {A1star[i,i]=-1
  A1star[i,(i+1)]=1}
  endcol=4*(N1+1)-1
  endrow=5*N1-1
  A<-matrix(0,nrow=endrow,ncol=endcol)
  A[1:N1,1:(N1+1)]<-A1
  
  A[(N1+1): (2*N1), 1:(N1+1)]<-A1
  A[(N1+1): (2*N1), ((N1+1)+1):(2*(N1+1))]<-A1
  
  A[(2*N1+1): (3*N1), 1:(N1+1)]<-A1
  A[(2*N1+1): (3*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
  
  A[(3*N1+1): (4*N1), 1:(N1+1)]<-A1
  A[(3*N1+1): (4*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
  A[(3*N1+1): (4*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
  
  A[(4*N1+1): (endrow), (3*(N1+1)+1):(endcol)]<-A1star
  
  b=rep(0,endrow)
  library(restriktor)
  fit.con <- restriktor(glmod, constraints = A,rhs=b,neq=0)
  betares<- coef(fit.con)
  betaresun<-coef(glmod)
  Xtrmat<-cbind(B,GrandB1,GrandB2,GrandB3)
  Omegahat<-(t(Xtrmat)%*%Xtrmat)*(1/ndf)
  QYpredvec<-Xtrmat%*%betares
  QYpred<-matrix(QYpredvec,ndf,m,byrow = TRUE)
  resmatfit<-QYOtr-QYpred
  ########################################
  residvec<-glmod$residuals
  resmat<-matrix(residvec,ndf,m,byrow = TRUE)
  library(refund)
  fpca1<-fpca.sc(resmat,center = TRUE,argvals=p,pve=0.99,var=TRUE)
  if(length(fpca1$evalues)>1)
  {sigmat<-fpca1$efunctions%*%diag(fpca1$evalues)%*%t(fpca1$efunctions) + fpca1$sigma2*diag(m)}
  if(length(fpca1$evalues)==1)
  {sigmat<-fpca1$evalues*fpca1$efunctions%*%t(fpca1$efunctions) + fpca1$sigma2*diag(m)}
  llist<-replicate(ndf,sigmat,simplify = FALSE)
  library(Matrix)
  Sigmat<-bdiag(llist)
  ##############################################
  D<-solve(t(Xtrmat)%*%Xtrmat)
  B<-t(Xtrmat)%*%Sigmat%*%Xtrmat
  sigmahat_ur<-D%*%B%*%D
  L_omega<-(chol(Omegahat)) #no transpose req #corrected version Feb-March 2023
  ##############################
  beta0est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    pred<-as.numeric(X1%*%betares[1:(N1+1)])
    pred
  }
  beta0p <- beta0est(p) #identifiable upto constant
  beta1est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    a<-(N1+1)+1
    b<-  2*(N1+1)
    pred<-as.numeric(X1%*%betares[a:b])
    pred
  }
  beta1p <- beta1est(p)
  
  beta2est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    a<-2*(N1+1)+1
    b<-  3*(N1+1)
    pred<-as.numeric(X1%*%betares[a:b])
    pred
  }
  beta2p <- beta2est(p)
  
  
  ########projection based band sample generation###############
  library(MASS)
  zgen<-function(...)
  {betacan_ur<-mvrnorm(n=1,mu=betaresun,Sigma=sigmahat_ur)
  Ystar<-as.numeric(L_omega%*%(betacan_ur))
  Xstar<-L_omega
  library(quadprog)
  #ATb> b0.
  Dmat = t(Xstar) %*% Xstar
  Amat = t(A) 
  bvec = b
  dvec = t(Xstar) %*% Ystar
  out<-solve.QP(Dmat = Dmat, dvec = dvec, Amat = Amat, bvec = bvec, meq = 0, factorized = F)
  betaproj<-out$solution #out$solution
  betaproj  
  }
  betagenmat<-sapply(1:2000,zgen)
  betagenmat<-t(betagenmat)
  
  
  B=nrow(betagenmat)
  
 bootmatestlist<-list()
  for(j in 1:4)
  {bootmatestlist[[j]]<- matrix(0,B,m)
  for (i in 1:B){
    betarestemp<-betagenmat[i,]#resultcvL[[i]]
    if(j<=3)
    {a=(j-1)*(N1+1)+1
    b= a+N1
    beta1estboot<-function(x){
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      pred<-as.numeric(X1%*%betarestemp[a:b])
      pred
    }
    zbern1boot <- beta1estboot(p)
    bootmatestlist[[j]][i,]<-zbern1boot}
    
    if(j>3)
    {a<-3*(N1+1)+1
    b<-4*(N1+1)-1
    beta1estboot<-function(x){
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      X1<-X1[,-1]
      pred<-as.numeric(X1%*%betarestemp[a:b])
      pred
    }
    zbern1boot <- beta1estboot(p)
    bootmatestlist[[j]][i,]<-zbern1boot}
  }
  }
  
 varB0<-apply(bootmatestlist[[1]],2,var)
 un <- rep(NA, B) 
 for(j in 1:B){
   un[j] <- max(abs((bootmatestlist[[1]][j,] - beta0p)/sqrt(varB0)))
 } 
  qn0<- quantile(un, 0.95)
  lb0<-beta0p-qn0*sqrt(varB0)
  ub0<- beta0p+qn0*sqrt(varB0)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn0<- quantile(un, (1-als[j]))
    lbtemp<-beta0p-qn0*sqrt(varB0)
    ubtemp<- beta0p+qn0*sqrt(varB0)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta0<-als[j]  
  
 
  varB1<-apply(bootmatestlist[[2]],2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[2]][j,] - beta1p)/sqrt(varB1)))
  } 
  qn1<- quantile(un, 0.95)
  lb1<-beta1p-qn1*sqrt(varB1)
  ub1<- beta1p+qn1*sqrt(varB1)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn1<- quantile(un, (1-als[j]))
    lbtemp<-beta1p-qn1*sqrt(varB1)
    ubtemp<- beta1p+qn1*sqrt(varB1)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta1<-als[j]  
  
  varB2<-apply(bootmatestlist[[3]],2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[3]][j,] - beta2p)/sqrt(varB2)))
  } 
  qn2<- quantile(un, 0.95)
  lb2<-beta2p-qn2*sqrt(varB2)
  ub2<- beta2p+qn2*sqrt(varB2)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn2<- quantile(un, (1-als[j]))
    lbtemp<-beta2p-qn2*sqrt(varB2)
    ubtemp<- beta2p+qn2*sqrt(varB2)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta2<-als[j]  
  
  
 ############h function######## identifiable upto additive constant
  hest<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    X1<-X1[,-1]
    pp1<-3*(N1+1)+1
    pp2<-length(betares) 
    pred<-as.numeric(X1%*%betares[pp1:pp2])
    pred
  }
  hestp <- hest(p)
  QxOtr<-df$QxOtr
  QXObarorig<-colMeans(QxOtr)
  QXObar<-colMeans(QXOtr)
  Ehvec<-hest(QXObar)
  gammaest=beta0p+Ehvec 
  #lines(p,gammaest,lty=2)
  
  ###CB for gamma##########
  bootmatgammaest<-matrix(0,B,m)
  for (i in 1:B){
    betarestemp<-betagenmat[i,]
    hestboot<-function(x){
      
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      X1<-X1[,-1]
      a<-3*(N1+1)+1
      b<-length(betarestemp) 
      pred<-as.numeric(X1%*%betarestemp[a:b])
      pred
    }
    
    beta1estboot<-function(x){
      
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      pred<-as.numeric(X1%*%betarestemp[1:(N1+1)])
      pred
    }
    b0estboot <- beta1estboot(p)
    Ehvecboot<-hestboot(QXObar)
    gammaestboot=b0estboot+Ehvecboot ###this is the additive effect gamma(p)
    bootmatgammaest[i,]<-gammaestboot
  }
  ##########################################################
  
  varG1<-apply(bootmatgammaest,2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatgammaest[j,] - gammaest)/sqrt(varG1)))
  }
  qn2<- quantile(un, 0.95)
  lbgamma<-gammaest-qn2*sqrt(varG1)
  ubgamma<- gammaest+qn2*sqrt(varG1)
  
  
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn1<- quantile(un, (1-als[j]))
    lbtemp<-gammaest-qn1*sqrt(varG1)
    ubtemp<- gammaest+qn1*sqrt(varG1)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_gamma<-als[j]  
  
  #####h function cb, h(0)=0##########
  ###return bands for beta0 and h still?
  varh<-apply(bootmatestlist[[4]],2,var)
  
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[4]][j,-1] - hestp[-1])/sqrt(varh[-1])))
  }
  qnh<- quantile(un, 0.95)
  lbh<-hestp-qnh*sqrt(varh)
  ubh<- hestp+qnh*sqrt(varh)
  
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn1<- quantile(un,(1-als[j]))
    lbtemp<-hestp-qn1*sqrt(varh)
    lbtemp<- hestp+qn1*sqrt(varh)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_h<-als[j] #0
  x<-p*(m2-m1)+m1
  result<-list(beta0p=beta0p,beta1p=beta1p,beta2p=beta2p,lb0=lb0,ub0=ub0,lb1=lb1,ub1=ub1,lb2=lb2,ub2=ub2,gammaest=gammaest,lbgamma=lbgamma,ubgamma=ubgamma,hestp=hestp,lbh=lbh,ubh=ubh,xh=x,m1=m1,m2=m2,pvalue_beta0=pvalue_beta0,pvalue_beta1=pvalue_beta1,pvalue_beta2=pvalue_beta2,pvalue_h=pvalue_h,pvalue_gamma=pvalue_gamma,resmatfit=resmatfit,betares=betares)
  return(result)
}
#Q=3

if(Q==3){
  
  X1 <- NULL
  for(k in 0:N1){
    X1 <- cbind(X1, dbeta(p, shape1=(k+1), shape2=N1-k+1))
  }
  B<-NULL
  for(i in 1:ntr)
  {B<-rbind(B,X1)}
  
  
  B1<-list()
  for(i in 1:ntr)
  {B1[[i]]<-matrix(0,m,ncol(B))
  for(k in 1:m){
    B1[[i]][k,]<-ztr[i,1]*X1[k,]
  }
  }
  GrandB1<-Reduce(rbind,B1)
  
  B2<-list()
  for(i in 1:ntr)
  {B2[[i]]<-matrix(0,m,ncol(B))
  for(k in 1:m){
    B2[[i]][k,]<-ztr[i,2]*X1[k,]
  }
  }
  GrandB2<-Reduce(rbind,B2)
  
  B3<-list()
  for(i in 1:ntr)
  {B3[[i]]<-matrix(0,m,ncol(B))
  for(k in 1:m){
    B3[[i]][k,]<-ztr[i,3]*X1[k,]
  }
  }
  GrandB3<-Reduce(rbind,B3)
  
  Qxvec<-as.vector(t(QxOtr))
  m1<-min(Qxvec)          
  m2<-max(Qxvec)
  QXOtr<-(QxOtr-m1)/(m2-m1) #scaling to [0,1]
  
  
  B4<-list()
  for(i in 1:ntr)
  {B4[[i]]<-matrix(0,m,ncol(B))
  X1temp <- NULL
  for(r in 0:N1){
    X1temp <- cbind(X1temp, dbeta(QXOtr[i,], shape1=(r+1), shape2=N1-r+1))
  }
  B4[[i]]<-X1temp
  }
  GrandB4<-Reduce(rbind,B4)
  GrandB4<- GrandB4[,-1] #dropping the first basis
  
  library(restriktor)
  glmod<-lm(Yvec~-1+B+GrandB1+GrandB2+GrandB3+GrandB4)
  summary(glmod)
  
  A1<-matrix(0,nrow=N1,ncol=(N1+1),byrow = TRUE)
  for(i in 1:(N1))
  {A1[i,i]=-1
  A1[i,(i+1)]=1}
  
  A1star<-matrix(0,nrow=(N1-1),ncol=(N1),byrow = TRUE)
  for(i in 1:(N1-1))
  {A1star[i,i]=-1
  A1star[i,(i+1)]=1}
  
  endcol=5*(N1+1)-1
  endrow=9*N1-1
  
  A<-matrix(0,nrow=endrow,ncol=endcol)
  A[1:N1,1:(N1+1)]<-A1
  
  A[(N1+1): (2*N1), 1:(N1+1)]<-A1
  A[(N1+1): (2*N1), ((N1+1)+1):(2*(N1+1))]<-A1
  
  A[(2*N1+1): (3*N1), 1:(N1+1)]<-A1
  A[(2*N1+1): (3*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
  
  A[(3*N1+1): (4*N1), 1:(N1+1)]<-A1
  A[(3*N1+1): (4*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
  
  A[(4*N1+1): (5*N1), 1:(N1+1)]<-A1
  A[(4*N1+1): (5*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
  A[(4*N1+1): (5*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
  
  A[(5*N1+1): (6*N1), 1:(N1+1)]<-A1
  A[(5*N1+1): (6*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
  A[(5*N1+1): (6*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
  
  A[(6*N1+1): (7*N1), 1:(N1+1)]<-A1
  A[(6*N1+1): (7*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
  A[(6*N1+1): (7*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
  
  A[(7*N1+1): (8*N1), 1:(N1+1)]<-A1
  A[(7*N1+1): (8*N1), (1*(N1+1)+1):(2*(N1+1))]<-A1
  A[(7*N1+1): (8*N1), (2*(N1+1)+1):(3*(N1+1))]<-A1
  A[(7*N1+1): (8*N1), (3*(N1+1)+1):(4*(N1+1))]<-A1
  A[(8*N1+1): (endrow), (4*(N1+1)+1):(endcol)]<-A1star
  b=rep(0,endrow)
  library(restriktor)
  fit.con <- restriktor(glmod, constraints = A,rhs=b,neq=0)
  betares<- coef(fit.con)
  betaresun<-coef(glmod)
  Xtrmat<-cbind(B,GrandB1,GrandB2,GrandB3,GrandB4)
  Omegahat<-(t(Xtrmat)%*%Xtrmat)*(1/ndf)
  QYpredvec<-Xtrmat%*%betares
  QYpred<-matrix(QYpredvec,ndf,m,byrow = TRUE)
  resmatfit<-QYOtr-QYpred
  
  ########################################
  residvec<-glmod$residuals
  resmat<-matrix(residvec,ndf,m,byrow = TRUE)
  library(refund)
  fpca1<-fpca.sc(resmat,center = TRUE,argvals=p,pve=0.99,var=TRUE)
  if(length(fpca1$evalues)>1)
  {sigmat<-fpca1$efunctions%*%diag(fpca1$evalues)%*%t(fpca1$efunctions) + fpca1$sigma2*diag(m)}
  if(length(fpca1$evalues)==1)
  {sigmat<-fpca1$evalues*fpca1$efunctions%*%t(fpca1$efunctions) + fpca1$sigma2*diag(m)}
  llist<-replicate(ndf,sigmat,simplify = FALSE)
  library(Matrix)
  Sigmat<-bdiag(llist)
  ##############################################
  D<-solve(t(Xtrmat)%*%Xtrmat)
  B<-t(Xtrmat)%*%Sigmat%*%Xtrmat
  sigmahat_ur<-D%*%B%*%D
  L_omega<-(chol(Omegahat)) #no transpose req #corrected version Feb-March 2023
  ##############################
  beta0est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    pred<-as.numeric(X1%*%betares[1:(N1+1)])
    pred
  }
  beta0p <- beta0est(p) #identifiable upto constant
  beta1est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    a<-(N1+1)+1
    b<-  2*(N1+1)
    pred<-as.numeric(X1%*%betares[a:b])
    pred
  }
  beta1p <- beta1est(p)
  
  beta2est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    a<-2*(N1+1)+1
    b<-  3*(N1+1)
    pred<-as.numeric(X1%*%betares[a:b])
    pred
  }
  beta2p <- beta2est(p)
  
  beta3est<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    a<-3*(N1+1)+1
    b<-  4*(N1+1)
    pred<-as.numeric(X1%*%betares[a:b])
    pred
  }
  beta3p <- beta3est(p)
  
  
  ########projection based band sample generation###############
  library(MASS)
  zgen<-function(...)
  {betacan_ur<-mvrnorm(n=1,mu=betaresun,Sigma=sigmahat_ur)
  Ystar<-as.numeric(L_omega%*%(betacan_ur))
  Xstar<-L_omega
  library(quadprog)
  #ATb> b0.
  Dmat = t(Xstar) %*% Xstar
  Amat = t(A) 
  bvec = b
  dvec = t(Xstar) %*% Ystar
  out<-solve.QP(Dmat = Dmat, dvec = dvec, Amat = Amat, bvec = bvec, meq = 0, factorized = F)
  betaproj<-out$solution #out$solution
  betaproj  
  }
  betagenmat<-sapply(1:2000,zgen)
  betagenmat<-t(betagenmat)
  
  
  B=nrow(betagenmat)
  
  bootmatestlist<-list()
  for(j in 1:5)
  {bootmatestlist[[j]]<- matrix(0,B,m)
  for (i in 1:B){
    betarestemp<-betagenmat[i,]#resultcvL[[i]]
    if(j<=4)
    {a=(j-1)*(N1+1)+1
    b= a+N1
    beta1estboot<-function(x){
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      pred<-as.numeric(X1%*%betarestemp[a:b])
      pred
    }
    zbern1boot <- beta1estboot(p)
    bootmatestlist[[j]][i,]<-zbern1boot}
    
    if(j>4)
    {a<-4*(N1+1)+1
    b<-5*(N1+1)-1
    beta1estboot<-function(x){
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      X1<-X1[,-1]
      pred<-as.numeric(X1%*%betarestemp[a:b])
      pred
    }
    zbern1boot <- beta1estboot(p)
    bootmatestlist[[j]][i,]<-zbern1boot}
  }
  }
  
  varB0<-apply(bootmatestlist[[1]],2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[1]][j,] - beta0p)/sqrt(varB0)))
  } 
  qn0<- quantile(un, 0.95)
  lb0<-beta0p-qn0*sqrt(varB0)
  ub0<- beta0p+qn0*sqrt(varB0)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn0<- quantile(un, (1-als[j]))
    lbtemp<-beta0p-qn0*sqrt(varB0)
    ubtemp<- beta0p+qn0*sqrt(varB0)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta0<-als[j]  
  
  
  varB1<-apply(bootmatestlist[[2]],2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[2]][j,] - beta1p)/sqrt(varB1)))
  } 
  qn1<- quantile(un, 0.95)
  lb1<-beta1p-qn1*sqrt(varB1)
  ub1<- beta1p+qn1*sqrt(varB1)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn1<- quantile(un, (1-als[j]))
    lbtemp<-beta1p-qn1*sqrt(varB1)
    ubtemp<- beta1p+qn1*sqrt(varB1)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta1<-als[j]  
  
  varB2<-apply(bootmatestlist[[3]],2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[3]][j,] - beta2p)/sqrt(varB2)))
  } 
  qn2<- quantile(un, 0.95)
  lb2<-beta2p-qn2*sqrt(varB2)
  ub2<- beta2p+qn2*sqrt(varB2)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn2<- quantile(un, (1-als[j]))
    lbtemp<-beta2p-qn2*sqrt(varB2)
    ubtemp<- beta2p+qn2*sqrt(varB2)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta2<-als[j]  
  
  varB3<-apply(bootmatestlist[[4]],2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[4]][j,] - beta3p)/sqrt(varB3)))
  } 
  qn3<- quantile(un, 0.95)
  lb3<-beta3p-qn3*sqrt(varB3)
  ub3<- beta3p+qn3*sqrt(varB3)
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn3<- quantile(un, (1-als[j]))
    lbtemp<-beta3p-qn3*sqrt(varB3)
    ubtemp<- beta3p+qn3*sqrt(varB3)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_beta3<-als[j]  
  ############h function######## identifiable upto additive constant
  hest<-function(x){
    
    n<-length(x)
    X1 <- NULL
    for(k in 0:N1){
      X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
    }
    X1<-X1[,-1]
    pp1<-4*(N1+1)+1
    pp2<-length(betares) 
    pred<-as.numeric(X1%*%betares[pp1:pp2])
    pred
  }
  hestp <- hest(p)
  QxOtr<-df$QxOtr
  QXObarorig<-colMeans(QxOtr)
  QXObar<-colMeans(QXOtr)
  Ehvec<-hest(QXObar)
  gammaest=beta0p+Ehvec 
  #lines(p,gammaest,lty=2)
  
  ###CB for gamma##########
  bootmatgammaest<-matrix(0,B,m)
  for (i in 1:B){
    betarestemp<-betagenmat[i,]
    hestboot<-function(x){
      
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      X1<-X1[,-1]
      a<-4*(N1+1)+1
      b<-length(betarestemp) 
      pred<-as.numeric(X1%*%betarestemp[a:b])
      pred
    }
    
    beta1estboot<-function(x){
      
      n<-length(x)
      X1 <- NULL
      for(k in 0:N1){
        X1 <- cbind(X1, dbeta(x, shape1=(k+1), shape2=N1-k+1))
      }
      pred<-as.numeric(X1%*%betarestemp[1:(N1+1)])
      pred
    }
    b0estboot <- beta1estboot(p)
    Ehvecboot<-hestboot(QXObar)
    gammaestboot=b0estboot+Ehvecboot ###this is the additive effect gamma(p)
    bootmatgammaest[i,]<-gammaestboot
  }
  ##########################################################
  
  varG1<-apply(bootmatgammaest,2,var)
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatgammaest[j,] - gammaest)/sqrt(varG1)))
  }
  qn2<- quantile(un, 0.95)
  lbgamma<-gammaest-qn2*sqrt(varG1)
  ubgamma<- gammaest+qn2*sqrt(varG1)
  
  
  ###calculate p-value for global test#######
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn1<- quantile(un, (1-als[j]))
    lbtemp<-gammaest-qn1*sqrt(varG1)
    ubtemp<- gammaest+qn1*sqrt(varG1)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_gamma<-als[j]  
  
  #####h function cb, h(0)=0##########
  ###return bands for beta0 and h still?
  varh<-apply(bootmatestlist[[5]],2,var)
  
  un <- rep(NA, B) 
  for(j in 1:B){
    un[j] <- max(abs((bootmatestlist[[5]][j,-1] - hestp[-1])/sqrt(varh[-1])))
  }
  qnh<- quantile(un, 0.95)
  lbh<-hestp-qnh*sqrt(varh)
  ubh<- hestp+qnh*sqrt(varh)
  
  als<-seq(0,1,by=0.000001)
  for(j in 1:length(als))
  {
    qn1<- quantile(un,(1-als[j]))
    lbtemp<-hestp-qn1*sqrt(varh)
    lbtemp<- hestp+qn1*sqrt(varh)
    cover0<-prod((0<=ubtemp)*(0>=lbtemp))
    if(cover0==0){break}
  }
  pvalue_h<-als[j] #0
  x<-p*(m2-m1)+m1
  result<-list(beta0p=beta0p,beta1p=beta1p,beta2p=beta2p,beta3p=beta3p,lb0=lb0,ub0=ub0,lb1=lb1,ub1=ub1,lb2=lb2,ub2=ub2,lb3=lb3,ub3=ub3,gammaest=gammaest,lbgamma=lbgamma,ubgamma=ubgamma,hestp=hestp,lbh=lbh,ubh=ubh,xh=x,m1=m1,m2=m2,pvalue_beta0=pvalue_beta0,pvalue_beta1=pvalue_beta1,pvalue_beta2=pvalue_beta2,pvalue_beta3=pvalue_beta3,pvalue_h=pvalue_h,pvalue_gamma=pvalue_gamma,resmatfit=resmatfit,betares=betares)
  return(result)}
}



