# patch_seedplane.py GrowPatch.cpp : start the seed quad in a given plane instead of the fixed x-y plane.
#   params "seed_vx", "seed_vy" ([x,y,z] each): explicit in-plane axes (normalised; vy is made orthogonal to vx).
#   params "seed_normal" ([nx,ny,nz]): sheet normal at the seed. vy = world z projected into the plane (world x if the sheet is
#     near-horizontal), vx = vy x n, so vx x vy = n: the patch starts on the sheet and its normal (front side) is n.
#   Neither given: unchanged (vx = +x, vy = +y, normal +z).
import sys
f = sys.argv[1]; s = open(f).read()
old = "    cv::Vec3f vx = {1,0,0};\n    cv::Vec3f vy = {0,1,0};\n"
assert s.count(old) == 1, s.count(old)
new = old + r'''    {
        // seed plane override (see params seed_normal / seed_vx / seed_vy)
        auto read_vec3 = [&](const char* key, cv::Vec3f& out) -> bool {
            if (!params.contains(key) || !params[key].is_array() || params[key].size() != 3) return false;
            out = cv::Vec3f(params[key][0].get_float(), params[key][1].get_float(), params[key][2].get_float());
            return cv::norm(out) > 1e-6;
        };
        cv::Vec3f ax, ay, nn;
        if (read_vec3("seed_vx", ax) && read_vec3("seed_vy", ay)) {
            ax /= cv::norm(ax); ay -= ax * ax.dot(ay); ay /= cv::norm(ay);
            vx = ax; vy = ay;
            std::cout << "seed plane from seed_vx/seed_vy: vx " << vx << " vy " << vy << std::endl;
        } else if (read_vec3("seed_normal", nn)) {
            nn /= cv::norm(nn);
            cv::Vec3f up = {0, 0, 1};
            if (std::abs(nn.dot(up)) > 0.9f) up = {1, 0, 0};
            cv::Vec3f py = up - nn * nn.dot(up); py /= cv::norm(py);
            cv::Vec3f px = py.cross(nn); px /= cv::norm(px);
            vx = px; vy = py;
            std::cout << "seed plane from seed_normal " << nn << ": vx " << vx << " vy " << vy << " (vx x vy = " << vx.cross(vy) << ")" << std::endl;
        }
    }
'''
s = s.replace(old, new)
open(f, 'w').write(s); print('patched', f)
