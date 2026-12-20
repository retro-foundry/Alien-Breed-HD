/* Mouse deltas and sensitivity must retain their units at every view size. */
#include "../src/player.c"
#include <assert.h>
#undef printf
#ifndef AB3D_DOS
#include "../src/input.c"
#else
/* The native DOS input regression separately exercises the INT 33h adapter. */
static MouseState test_mouse;
void input_read_mouse(MouseState *mouse) { *mouse=test_mouse; }
#endif

RendererState g_renderer;
int renderer_get_width(void) { return g_renderer.width; }
int renderer_get_height(void) { return g_renderer.height; }
void audio_play_sample(int sample,int volume) { (void)sample;(void)volume; }

static void set_mouse(int dx,int dy)
{
#ifdef AB3D_DOS
    test_mouse.dx=dx;test_mouse.dy=dy;
#else
    input_consume_mouse_deltas();
    input_accumulate_mouse_motion(dx,dy);
#endif
}

static void check_view_sizes(void)
{
    KeyBindings keys={0};
    uint8_t key_map[128]={0};
    keys.forward=1;keys.backward=2;keys.sidestep_left=3;keys.sidestep_right=4;
    keys.run=5;keys.fire=6;keys.turn_left=7;keys.turn_right=8;
    const int sizes[][2]={{320,200},{320,240},{256,192},{192,144},{128,96},
        {640,480},{960,540},{1280,720},{1920,1080},{3840,2160},{0,0}};
    for (unsigned size=0; size<sizeof(sizes)/sizeof(sizes[0]); size++) {
        /* Vary presented and internal dimensions independently, including a
         * window which is temporarily minimized during a mode change. */
        g_renderer.present_width=sizes[size][0];g_renderer.present_height=sizes[size][1];
        g_renderer.width=size%2?1280:320;g_renderer.height=size%2?720:240;
        for(int player=0;player<2;player++) {
            PlayerState *plr=player?&g_state.plr2:&g_state.plr1;
            for(int invert=0;invert<2;invert++) {
                g_state.cfg_mouse_look_invert_y=invert!=0;
                for(int delta=-40;delta<=40;delta++) {
                    plr->s_angpos=1024;plr->s_look_y=0;
                    set_mouse(delta,-delta);
                    player_mouse_kbd_control(plr,key_map,&keys,&g_state,1);
                    assert(plr->s_angpos==((1024+delta*MOUSE_TURN_SCALE)&ANGLE_MASK));
                    assert(plr->s_look_y==(invert?delta:-delta));
                }
            }
            plr->s_angpos=1024;
            set_mouse(7,0);
            player_mouse_control(plr,key_map,&keys,&g_state,1);
            assert(plr->s_angpos==1031);
        }
    }
}

#ifndef AB3D_DOS
static void check_sensitivity(void)
{
    const int rates[]={10,25,50,100,150,200,400};
    MouseState mouse;
    for(unsigned rate=0;rate<sizeof(rates)/sizeof(rates[0]);rate++) {
        int total_x=0,total_y=0;
        g_state.cfg_mouse_sensitivity=rates[rate];
        g_mouse_sensitivity_remainder_x=g_mouse_sensitivity_remainder_y=0;
        for(int i=0;i<100;i++) {
            set_mouse(1,-1);
            input_read_mouse(&mouse);
            total_x+=mouse.dx;total_y+=mouse.dy;
        }
        assert(total_x==rates[rate] && total_y==-rates[rate]);
    }
    g_state.cfg_mouse_sensitivity=25;
    g_mouse_sensitivity_remainder_x=g_mouse_sensitivity_remainder_y=0;
    set_mouse(4,-4);
    g_gamepad_mouse_dx=7;g_gamepad_mouse_dy=-7;
    input_read_mouse(&mouse);
    assert(mouse.dx==8 && mouse.dy==-8);
    g_state.cfg_mouse_sensitivity=MOUSE_SENSITIVITY_PERCENT_DEFAULT;
    input_consume_mouse_deltas();
}
#endif

int main(void)
{
    game_state_init(&g_state);
    g_state.cfg_mouse_look=true;
    math_tables_init();
#ifndef AB3D_DOS
    check_sensitivity();
#endif
    check_view_sizes();
    puts("PASS: relative mouse counts, turn and look are independent of screen size");
    return 0;
}
