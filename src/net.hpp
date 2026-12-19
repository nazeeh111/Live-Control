#pragma once
#include "worlds.hpp"

namespace live {
constexpr int H = 16;
using Hidden = std::array<double,H>;
using Prob = std::array<double,ACTIONS>;

template<int Out> struct Net {
    // Unit-stride hidden dimension for both the actor and critic.
    std::array<Hidden,DIM> w{};
    Hidden b{};
    std::array<Hidden,Out> v{};
    std::array<double,Out> c{};
    template<class F> void each(F f) {
        for (auto &row:w) for (auto &a:row) f(a);
        for (auto &a:b) f(a);
        for (auto &row:v) for (auto &a:row) f(a);
        for (auto &a:c) f(a);
    }
    void init(Rng &rng) {
        for (auto &row:w) for (auto &a:row) a=rng.sym(.85);
        for (auto &row:v) for (auto &a:row) a=rng.sym(Out==1?.42:.01);
    }
    Hidden features(const Obs &x) const {
        Hidden h=b;
        for (int i=0;i<DIM;i++) if(x[i]!=0)
            for (int j=0;j<H;j++) h[j]+=w[i][j]*x[i];
        for(double &a:h) a/=1+abs(a); // softsign
        return h;
    }
    double output(const Hidden &h,int k) const {
        double r=c[k];
        for (int j=0;j<H;j++) r+=v[k][j]*h[j];
        return r;
    }
    double value(const Obs &x) const {return output(features(x),0);}
    Prob policy(const Hidden &h,int n) const {
        Prob p{};
        double peak=-1e100,s=0;
        for (int k=0;k<n;k++) { p[k]=output(h,k); peak=max(peak,p[k]); }
        for (int k=0;k<n;k++) { p[k]=std::exp(max(-80.,p[k]-peak)); s+=p[k]; }
        for (int k=0;k<n;k++) p[k]/=s;
        return p;
    }
    void accumulate(Net &g,const Obs &x,const Hidden &h,const double *delta,int n) const {
        Hidden dh{};
        for (int k=0;k<n;k++) {
            g.c[k]+=delta[k];
            for (int j=0;j<H;j++) {
                g.v[k][j]+=h[j]*delta[k];
                dh[j]+=v[k][j]*delta[k];
            }
        }
        for (int j=0;j<H;j++) {
            dh[j]*=sq(1-abs(h[j]));
            g.b[j]+=dh[j];
        }
        for (int i=0;i<DIM;i++) if(x[i]!=0)
            for (int j=0;j<H;j++) g.w[i][j]+=x[i]*dh[j];
    }
};
struct Norm { double grad=0, update=0; };
template<int Out> struct Optim {
    Net<Out> net, m, v;
    double p1=1, p2=1;
    void restart() {m={}; v={}; p1=p2=1;}
    Norm apply(Net<Out> &g, int count, double lr) {
        double norm=0;
        g.each([&](double x){norm+=x*x;});
        norm=sqrt(norm)/count;
        double scale=min(1.,.5/(norm+1e-12))/count;
        p1*=.9; p2*=.999;
        double a=lr/(1-p1), b=1/(1-p2), l2=0;
        auto step=[&](auto &theta,auto &moment,auto &second,const auto &grad){
            for (size_t j=0;j<theta.size();j++){
                double f=scale*grad[j];
                moment[j]=.9*moment[j]+.1*f;
                second[j]=.999*second[j]+.001*f*f;
                double u=a*moment[j]/(sqrt(b*second[j])+1e-5);
                theta[j]+=u; l2+=u*u;
            }
        };
        for(int i=0;i<DIM;i++) step(net.w[i],m.w[i],v.w[i],g.w[i]);
        step(net.b,m.b,v.b,g.b);
        for(int i=0;i<Out;i++) step(net.v[i],m.v[i],v.v[i],g.v[i]);
        step(net.c,m.c,v.c,g.c);
        return {norm,sqrt(l2)};
    }
};
using Actor=Optim<ACTIONS>;
using Critic=Optim<1>;
inline int draw_action(const Prob &p,int n,Rng &rng) {
    double u=rng.u();
    for(int j=0;j<n-1;j++) if((u-=p[j])<=0) return j;
    return n-1;
}
} // namespace live
