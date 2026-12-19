#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace live {
using U64 = std::uint64_t;
using std::abs;
using std::clamp;
using std::max;
using std::min;
using std::sqrt;
constexpr double pi = 3.14159265358979323846;
constexpr int DIM = 8, ACTIONS = 4;
using Obs = std::array<double, DIM>;
constexpr double sq(double x) { return x * x; }

// SplitMix64. Each environment, sampler and shuffle has its own state.
inline U64 mix(U64 a) {
    a = (a ^ (a >> 30)) * 0xbf58476d1ce4e5b9ULL;
    a = (a ^ (a >> 27)) * 0x94d049bb133111ebULL;
    return a ^ (a >> 31);
}
struct Rng {
    U64 state = 0;
    U64 next() { return mix(state += 0x9e3779b97f4a7c15ULL); }
    double u() { return (next() >> 11) * 0x1p-53; }
    double sym(double k = 1) { return (2*u()-1)*k; }
    int choice(int n) { return int(u()*n); }
};
enum Task { Catch, Stock, Grid, Track, Chain, Cart, Acrobot, Cards, Traffic,
            Mountain, Pendulum, Tasks };
struct Spec {
    const char *name;
    int actions, limit;
    double lo, hi, train_scale;
    double scaled(double r) const { return (r-lo)/(hi-lo); }
};
// Fixed task references. They are affine coordinates, not clipping limits.
constexpr Spec specs[Tasks] = {
    {"catch", 3, 8, -0.75, 1, 1},
    {"stock", 4, 32, -130, -20, 0.2},
    {"grid", 4, 50, -45, 0, 0.2},
    {"track", 3, 64, -95, -10, 0.5},
    {"chain", 2, 40, 0, 28, 1},
    {"cart", 2, 500, 20, 500, 0.1},
    {"acrobot", 3, 500, -500, -80, 0.1},
    {"cards", 2, 22, -0.4, 0, 1},
    {"traffic", 2, 64, -450, -65, 0.1},
    {"mountain", 3, 200, -200, -100, 0.1},
    {"pendulum", 3, 200, -1300, -150, 0.1}
};
inline int task_id(const std::string &s) {
    for (int i=0;i<Tasks;++i) if (s==specs[i].name) return i;
    throw std::invalid_argument("unknown task "+s);
}
inline double wrap(double x) {
    while (x>pi) x-=2*pi;
    while (x< -pi) x+=2*pi;
    return x;
}

// Book equations with unit lengths, masses and moments, centres at 1/2.
using Joint = std::array<double, 4>;
inline Joint deriv(Joint y, double tau) {
    const auto [q,r,v,w] = y;
    double c=std::cos(r), s=std::sin(r), d=3.5+c, e=1.25+0.5*c;
    double g=4.9*std::sin(q+r);
    double f=g + 14.7*std::sin(q) - 0.5*s*w*(2*v+w);
    double dw=(tau-g-0.5*s*v*v+e*f/d)/(1.25-e*e/d);
    return {v,w,-(f+e*dw)/d,dw};
}
inline Joint advance(Joint y, double torque) {
    auto add=[&](Joint k,double h){
        for(int i=0;i<4;i++) k[i]=y[i]+h*k[i];
        return k;
    };
    Joint a=deriv(y,torque), b=deriv(add(a,.1),torque);
    Joint c=deriv(add(b,.1),torque), d=deriv(add(c,.2),torque);
    for(int i=0;i<4;i++) y[i]+=(a[i]+2*(b[i]+c[i])+d[i])/30.;
    y[0]=wrap(y[0]); y[1]=wrap(y[1]);
    y[2]=clamp(y[2],-4*pi,4*pi); y[3]=clamp(y[3],-9*pi,9*pi);
    return y;
}
struct Outcome { double reward; bool terminal; };
struct Env {
    Rng rng;
    int age=0;
    double x=0,y=0,z=0,w=0,k=0,ret=0;

    int card() { return min(10,1+rng.choice(13)); }
    static void draw(double &total, double &soft, int a) {
        total+=a;
        if (a==1 && total<=11) { total+=10; soft=1; }
        if (total>21 && soft) { total-=10; soft=0; }
    }
    void reset(int t) {
        age=0; ret=x=y=z=w=k=0;
        switch (t) {
        case Catch: x=3; y=rng.choice(7); break;
        case Stock: x=rng.choice(5); z=rng.choice(2); break;
        case Grid:
            x=0; y=rng.choice(7); z=6; w=rng.choice(7); break;
        case Track:
            x=rng.sym(); y=rng.sym(.25); z=rng.sym(); w=rng.sym(.08); break;
        case Chain: y=rng.choice(2); break;
        case Cart: x=rng.sym(.05); y=rng.sym(.05); z=rng.sym(.05); w=rng.sym(.05); break;
        case Acrobot: x=rng.sym(.1); y=rng.sym(.1); z=rng.sym(.1); w=rng.sym(.1); break;
        case Cards:
            k=card(); draw(z,w,int(k)); draw(z,w,card());
            draw(x,y,card()); draw(x,y,card()); break;
        case Traffic:
            x=rng.choice(4); y=rng.choice(4); z=rng.choice(2); w=rng.choice(2); break;
        case Mountain: x=-.5+rng.sym(.1); break;
        case Pendulum: x=rng.sym(pi); y=rng.sym(); break;
        default: throw std::invalid_argument("task out of range");
        }
    }
    Obs observe(int t) const {
        switch(t) {
        case Catch: return {(y-x)/3, (x-3)/3, (y-3)/3, age/8.};
        case Stock: return {(x-4)/4,y/3,2*z-1,age/32.};
        case Grid: return {(z-x)/6,(w-y)/6,(x-3)/3,(y-3)/3,
                           double(x==2 && y>=2 && y<=4),age/50.};
        case Track: return {x-z,y,w,x,z,age/64.};
        case Chain: return {x/6,2*y-1,age/40.};
        case Cart: return {x/2.4,y,z/.21,w/2};
        case Acrobot: return {std::cos(x),std::sin(x),std::cos(y),std::sin(y),z/4,w/6};
        case Cards: return {(x-16)/5,y,(k-5)/5,double(k==1)};
        case Traffic: return {x/6,y/6,2*z-1,2*w-1,(x-y)/6,age/64.};
        case Mountain: return {x+.3, y/.035};
        case Pendulum: return {std::cos(x),std::sin(x),y/4};
        default: throw std::invalid_argument("task out of range");
        }
    }
    // A time limit is reported separately by the caller, never as success.
    Outcome step(int t,int a) {
        ++age;
        switch(t) {
        case Catch:
            x=clamp(x+a-1,0.,6.);
            if (rng.u()<.13) y=clamp(y+(rng.choice(2)?1:-1),0.,6.);
            return {age<8?0.:(x==y?1.:-1.),age==8};
        case Stock: {
            double d=rng.choice(3)+z;
            x=min(8.,x+y)-d;
            double cost=.3*max(0.,x)+2*max(0.,-x)+.15*a;
            y=a; x=max(x,0.);
            if(rng.u()<.14) z=1-z;
            return {-cost,age==32};
        }
        case Grid: {
            if(rng.u()<.1) a=rng.choice(4);
            double nx=clamp(x+(a==0)-(a==1),0.,6.);
            double ny=clamp(y+(a==2)-(a==3),0.,6.);
            if (nx!=3 || ny<2 || ny>4) {x=nx; y=ny;}
            bool win=x==z && y==w;
            return {win?5.:-1.,win || age==50};
        }
        case Track: {
            y=.83*y+.11*(a-1)+rng.sym(.04);
            x=clamp(x+y,-3.,3.);
            z+=w;
            if(abs(z)>1) {w=-w; z=clamp(z,-1.,1.);}
            return {-abs(x-z)-.03*(a!=1),age==64};
        }
        case Chain: {
            // A small immediate payoff competes with a distant recurrent payoff.
            bool right=a==int(y);
            if (rng.u()<.15) right=!right;
            x=clamp(x+(right?1:-1),0.,6.);
            if(rng.u()<.12) y=1-y;
            return {x==6?1.:(x==0?.04:0.),age==40};
        }
        case Cart: {
            const double c=std::cos(z), s=std::sin(z);
            double h=((a?10.:-10.)+.05*w*w*s)/1.1;
            double b=(9.8*s-c*h)/(.5*(4./3.-.1*c*c/1.1));
            x+=.02*y; z+=.02*w;
            y+=.02*(h-.05*b*c/1.1); w+=.02*b;
            return {1.,abs(x)>2.4 || abs(z)>pi/15};
        }
        case Acrobot: {
            auto j=advance({x,y,z,w},a-1);
            x=j[0]; y=j[1]; z=j[2]; w=j[3];
            bool done=-std::cos(x)-std::cos(x+y)>1;
            return {done?0.:-1.,done};
        }
        case Cards:
            if(a) {
                draw(x,y,card());
                return {x>21?-1.:0.,x>21};
            }
            while(z<17) draw(z,w,card());
            return {z>21 || x>z?1.:(z==x?0.:-1.),true};
        case Traffic: {
            // Changing green incurs a lost service slot. Arrivals are bursty.
            if(a==int(z)) {
                double &q=a?y:x; q=max(0.,q-2);
            }
            z=a;
            if(rng.u()<.09) w=1-w;
            x=min(20.,x+(rng.u()<.22+.43*w)+(rng.u()<.1));
            y=min(20.,y+(rng.u()<.65-.43*w)+(rng.u()<.1));
            return {-x-y,age==64};
        }
        case Mountain:
            y=clamp(y+.001*(a-1)-.0025*std::cos(3*x),-.07,.07);
            x=clamp(x+y,-1.2,.6);
            if(x<=-1.2 && y<0) y=0;
            return {-1.,x>=.5 && y>=0};
        case Pendulum: {
            double u=2.*(a-1), cost=sq(x)+.1*sq(y)+.001*sq(u);
            y=clamp(y+.05*(15*std::sin(x)+3*u),-8.,8.);
            x=wrap(x+.05*y);
            return {-cost,false};
        }
        default: throw std::invalid_argument("task out of range");
        }
    }
};
} // namespace live
