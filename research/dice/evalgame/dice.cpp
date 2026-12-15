// Exact (up to roundoff) evaluation for two vs. one die. No simulation.
#ifdef _WIN32
# define API extern "C" __declspec(dllexport)
#else
# define API extern "C"
#endif

namespace {
constexpr int D=19, R=21, C=6, B=1<<18;
using Action=unsigned char;
inline int index(int hand,int depth,int bid) {
    return ((hand*D+depth)*D+bid)*D;
}
struct Game {
    double row[R], col[C];
    double true_bid[D][R][C] = {};
    double transpose[D][C][R] = {};
    Game(){
        for(int j=0;j<C;++j) col[j]=1./6.;
        int i=0;
        for(int x=1;x<=6;++x) for(int y=x;y<=6;++y,++i) {
            row[i]=(x==y ? 1. : 2.)/36.;
            for(int j=0;j<C;++j) for(int b=1;b<D;++b) {
                int f=1+(b-1)%6, qty=1+(b-1)/6;
                int n=(x==f||x==6)+(y==f||y==6)+(j+1==f||j+1==6);
                true_bid[b][i][j]=transpose[b][j][i]=(n>=qty);
            }
        }
    }
};

// The fixed policy may forget the earlier bids. The responder remembers
// every one of them. Never merge histories with different posterior weights.
template<int Seat,int Mine,int Opp,bool Mix=false>
struct Response {
    const double *policy;
    const double (*truth)[Mine][Opp];
    int size=1;
    double *scratch=nullptr;
    const Action *pure=nullptr;
    Action *choice=nullptr;

    double fixed(int o, int d, int b, int mask, int a) const {
        if(!Mix && pure) return pure[o*B+mask]==a;
        return policy[index(o,d,b)+a];
    }

    // A snapshot ID is hidden for an entire hand. Propagate it as part of
    // the opponent's type, and marginalize it ONLY for call payoffs.
    void marginal(const double *r,double *v) const {
        for(int o=0;o<Opp;++o) v[o]=r[o];
        if(Mix) for(int k=1;k<size;++k)
            for(int o=0;o<Opp;++o) v[o]+=r[k*Opp+o];
    }

    // r[o] includes the opponent hand prior and EVERY past action probability
    // of that hand. v[i] omits my hand prior and my own past actions.
    void solve(int d, int b, int mask, const double *r, double *v) const {
        double child[Mine], mass_by_hand[Opp], single[Opp];
        const int types=(Mix?size:1)*Opp;
        double *next=Mix?scratch+d*types:single;
        if((d&1)==Seat) {
            // Either call an untrue bid or choose ANY higher bid. The call is
            // absent at the root, where zero is a harmless lower bound.
            marginal(r,mass_by_hand);
            for(int i=0;i<Mine;++i) {
                double val=0;
                if(b) for(int o=0;o<Opp;++o) val+=mass_by_hand[o]*(1.-truth[b][i][o]);
                v[i]=val;
                if(choice) choice[i*B+mask]=0;
            }
            for(int a=b+1;a<D;++a) {
                solve(d+1,a,mask|(1<<(a-1)),r,child);
                for(int i=0;i<Mine;++i) if(child[i]>v[i] || (!b && a==1)) {
                    v[i]=child[i];
                    if(choice) choice[i*B+mask]=static_cast<Action>(a);
                }
            }
        } else {
            // When they call a truthful bid, we win.
            for(int o=0;o<types;++o) next[o]=r[o]*fixed(o,d,b,mask,0);
            marginal(next,mass_by_hand);
            for(int i=0;i<Mine;++i) {
                double val=0;
                for(int o=0;o<Opp;++o) val+=mass_by_hand[o]*truth[b][i][o];
                v[i]=val;
            }
            for(int a=b+1;a<D;++a) {
                double mass=0;
                for(int o=0;o<types;++o) {
                    next[o]=r[o]*fixed(o,d,b,mask,a);
                    mass+=next[o];
                }
                if(mass>0.) {
                    solve(d+1,a,mask|(1<<(a-1)),next,child);
                    for(int i=0;i<Mine;++i) v[i]+=child[i];
                }
            }
        }
    }
    double run(const double *mine, const double *opp, const double *w=nullptr) const {
        double v[Mine],val=0;
        if(Mix) {
            double *initial=scratch+D*size*Opp;
            for(int k=0;k<size;++k) for(int o=0;o<Opp;++o) initial[k*Opp+o]=w[k]*opp[o];
            opp=initial;
        }
        solve(0,0,0,opp,v);
        for(int i=0;i<Mine;++i) val+=mine[i]*v[i];
        return val;
    }
};

// A fixed pure policy can use the full public history, so depth and last
// bid no longer suffice for fixed-policy evaluation.
struct Pair {
    const Game &g;
    const double *p,*q;
    const Action *pure_p,*pure_q;
    double play(int i,int j,int d,int b,int mask) const {
        const int h=(d&1)?j:i;
        const Action *pure=(d&1)?pure_q:pure_p;
        const double call=(d&1)?g.true_bid[b][i][j]:1.-g.true_bid[b][i][j];
        if(pure) {
            const int a=pure[h*B+mask];
            if(!a) return call;
            return play(i,j,d+1,a,mask|(1<<(a-1)));
        }
        const double *s=((d&1)?q:p)+index(h,d,b);
        double v=s[0]*call;
        for(int a=b+1;a<D;++a) if(s[a]>0.)
            v+=s[a]*play(i,j,d+1,a,mask|(1<<(a-1)));
        return v;
    }
};
}

API void dice_best(const double *p, const double *q, double *ans){
    const Game g;
    ans[0]=Response<0,R,C>{q,g.true_bid}.run(g.row,g.col);
    ans[1]=1.-Response<1,C,R>{p,g.transpose}.run(g.col,g.row);
}

API void dice_oracle(const double *p, const double *q, const Action *pure_p,
                     const Action *pure_q, Action *row, Action *col, double *ans) {
    const Game g;
    ans[0]=Response<0,R,C>{q,g.true_bid,1,nullptr,pure_q,row}.run(g.row,g.col);
    ans[1]=1.-Response<1,C,R>{p,g.transpose,1,nullptr,pure_p,col}.run(g.col,g.row);
}

API double dice_tree(const double *p, const double *q, const Action *pure_p,
                     const Action *pure_q) {
    const Game g;
    const Pair pair{g,p,q,pure_p,pure_q};
    double v=0.;
    for(int i=0;i<R;++i) for(int j=0;j<C;++j)
        v+=g.row[i]*g.col[j]*pair.play(i,j,0,0,0);
    return v;
}

API void dice_best_mix(const double *p, const double *q, const double *w,
                       int size, double *scratch, double *ans){
    const Game g;
    ans[0]=Response<0,R,C,true>{q,g.true_bid,size,scratch}.run(g.row,g.col,w);
    ans[1]=1.-Response<1,C,R,true>{p,g.transpose,size,scratch}.run(g.col,g.row,w);
}

// For FIXED policies depth and last bid are sufficient conditional on a deal.
API double dice_value(const double *p, const double *q) {
    const Game g;
    double sum=0.;
    for(int i=0;i<R;++i) for(int j=0;j<C;++j) {
        double v[D][D];
        for(int d=D-1;d>=0;--d) for(int b=d;b<(d ? D : 1);++b) {
            const double *s=(d&1)?q+index(j,d,b):p+index(i,d,b);
            double value=s[0]*((d&1)?g.true_bid[b][i][j]:1.-g.true_bid[b][i][j]);
            for(int a=b+1;a<D;++a) value+=s[a]*v[d+1][a];
            v[d][b]=value;
        }
        sum+=g.row[i]*g.col[j]*v[0][0];
    }
    return sum;
}
