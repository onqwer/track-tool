// JACK probe: feeds N known inputs, captures 2 outputs, counts xruns, reads DSP load. Same for every engine.
// usage: probe <seconds> <nout> <capture.f32> <impulse 0|1>
#include <jack/jack.h>
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <stdatomic.h>
static jack_port_t *in[2], *out[64]; static int nout, imp; static float *cap; static size_t cn, cmax; static atomic_int xr; static jack_client_t *c; static atomic_int go;
static atomic_ullong frame; static unsigned long long cap0; static double ep0;
static int proc(jack_nframes_t n, void* a){ (void)a; unsigned long long f=frame;
  for(int k=0;k<nout;k++){ float*o=jack_port_get_buffer(out[k],n);
    for(jack_nframes_t i=0;i<n;i++){ unsigned long long t=f+i;
      if(imp) o[i]=(t%48000==0)?0.5f:0.0f;
      else o[i]=((float)((int)((t*(2*k+3)+k*7919)%65536)-32768))/65536.0f; } }   // exact ramps, unique per channel
  float*a0=jack_port_get_buffer(in[0],n),*a1=jack_port_get_buffer(in[1],n);
  if(go&&!cn) {cap0=f; struct timespec ts; clock_gettime(CLOCK_REALTIME,&ts); ep0=ts.tv_sec+ts.tv_nsec*1e-9;}
  if(go) for(jack_nframes_t i=0;i<n&&cn<cmax;i++){cap[2*cn]=a0[i];cap[2*cn+1]=a1[i];cn++;}
  frame=f+n; return 0;}
static int xrun(void*a){(void)a;xr++;return 0;}
int main(int ac,char**av){ double secs=atof(av[1]); nout=atoi(av[2]); imp=atoi(av[4]); (void)ac;
  c=jack_client_open("probe",JackNoStartServer,NULL); if(!c){puts("no jack");return 1;}
  unsigned sr=jack_get_sample_rate(c); cmax=(size_t)(secs*sr); cap=calloc(cmax*2,4); memset(cap,0,cmax*8);
  in[0]=jack_port_register(c,"in_1",JACK_DEFAULT_AUDIO_TYPE,JackPortIsInput,0); in[1]=jack_port_register(c,"in_2",JACK_DEFAULT_AUDIO_TYPE,JackPortIsInput,0);
  for(int k=0;k<nout;k++){char b[32];sprintf(b,"out_%d",k+1);out[k]=jack_port_register(c,b,JACK_DEFAULT_AUDIO_TYPE,JackPortIsOutput,0);}
  jack_set_process_callback(c,proc,0); jack_set_xrun_callback(c,xrun,0); jack_activate(c); puts("READY"); fflush(stdout);
  char line[64]; if(!fgets(line,64,stdin)) return 1;            // wait until the runner has connected ports
  go=1; int x0=xr; double sum=0,mx=0; int m=0; while(cn<cmax){usleep(50000); float l=jack_cpu_load(c); sum+=l; if(l>mx)mx=l; m++;}
  printf("{\"sr\":%u,\"period\":%u,\"ep0\":%.6f,\"cap0\":%llu,\"xruns\":%d,\"load_avg\":%.2f,\"load_max\":%.2f}\n",sr,jack_get_buffer_size(c),ep0,cap0,xr-x0,sum/m,mx);
  FILE*f=fopen(av[3],"wb"); fwrite(cap,8,cn,f); fclose(f); jack_client_close(c); return 0;}
