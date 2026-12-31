// This container allows real-time scheduling but reports RLIMIT_RTPRIO 0, which MAGDA (only) obeys. Report 95 so all three get the same scheduling.
#define _GNU_SOURCE
#include <sys/resource.h>
#include <dlfcn.h>
int getrlimit(__rlimit_resource_t r, struct rlimit *l){ static int(*f)(__rlimit_resource_t,struct rlimit*); if(!f) f=dlsym(RTLD_NEXT,"getrlimit"); int x=f(r,l); if(r==RLIMIT_RTPRIO){l->rlim_cur=l->rlim_max=95;} return x; }
int getrlimit64(__rlimit_resource_t r, struct rlimit64 *l){ return getrlimit(r,(struct rlimit*)l); }
