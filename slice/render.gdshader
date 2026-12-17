shader_type spatial;
render_mode cull_disabled, specular_schlick_ggx;

uniform sampler2D base_tex : source_color, filter_linear_mipmap_anisotropic;
uniform sampler2D normal_tex : hint_normal, filter_linear_mipmap_anisotropic;
uniform sampler2D arm_tex : filter_linear_mipmap_anisotropic;

void fragment() {
    ALBEDO = texture(base_tex, UV).rgb;
    NORMAL_MAP = texture(normal_tex, UV).rgb;
    NORMAL_MAP_DEPTH = 1.0;
    vec3 arm = texture(arm_tex, UV).rgb;
    AO = arm.r;
    ROUGHNESS = arm.g;
    METALLIC = arm.b;
}
