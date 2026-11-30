// The same camera projection as render.py, with animation and interaction on the GPU.
export class MeshPreview {
    constructor(canvas, buffer) {
        this.canvas = canvas;
        const length = new DataView(buffer).getUint32(0, true);
        this.scene = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
        const offset = 4 + length;
        this.indices = new Uint32Array(buffer, offset, this.scene.index_count);
        this.vertices = new Float32Array(buffer, offset + this.indices.byteLength);
        const gl = this.gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
        if (!gl) throw new Error("WebGL 2 is required for the interactive camera.");
        const compile = (type, source) => {
            const shader = gl.createShader(type); gl.shaderSource(shader, source); gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
            return shader;
        };
        const vertex = compile(gl.VERTEX_SHADER, `#version 300 es
            in vec3 position;
            uniform vec3 eye, right, down, forward;
            uniform vec2 focal;
            out vec3 world;
            void main() {
                world = position;
                vec3 delta = position - eye;
                vec3 p = vec3(dot(delta,right), dot(delta,down), dot(delta,forward));
                gl_Position = vec4(p.x*focal.x, -p.y*focal.y, 1.00001*p.z-0.1000005, p.z);
            }`);
        const fragment = compile(gl.FRAGMENT_SHADER, `#version 300 es
            precision highp float;
            in vec3 world;
            uniform vec3 eye, light;
            uniform bool floorPass;
            out vec4 color;
            void main() {
                if (floorPass) { color=vec4(vec3(200.0/255.0),1.0); return; }
                vec3 n=normalize(cross(dFdx(world),dFdy(world)));
                if(dot(n,eye-world)<0.0) n=-n;
                float shade=0.3+0.7*max(dot(n,light),0.0);
                color=vec4(vec3(170.0,190.0,235.0)/255.0*shade,1.0);
            }`);
        this.program = gl.createProgram(); gl.attachShader(this.program, vertex); gl.attachShader(this.program, fragment);
        gl.linkProgram(this.program); gl.deleteShader(vertex); gl.deleteShader(fragment);
        if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
        this.position = gl.getAttribLocation(this.program, "position");
        this.uniform = Object.fromEntries(["eye", "right", "down", "forward", "focal", "light", "floorPass"].map(k => [k, gl.getUniformLocation(this.program, k)]));
        this.vertexBuffer = gl.createBuffer(); this.indexBuffer = gl.createBuffer(); this.floorBuffer = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.indexBuffer); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, this.indices, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.vertexBuffer); gl.bufferData(gl.ARRAY_BUFFER, this.scene.vertex_count * 12, gl.DYNAMIC_DRAW);
        gl.enable(gl.DEPTH_TEST); gl.clearColor(245/255,245/255,245/255,1);
        this.frame = -1;
    }
    draw(camera, frame, width, height) {
        const gl = this.gl, scene = this.scene;
        const scale = Math.min(1, 900 / Math.max(width, height));
        width = Math.max(1, Math.round(width * scale)); height = Math.max(1, Math.round(height * scale));
        if (this.canvas.width !== width || this.canvas.height !== height) { this.canvas.width=width; this.canvas.height=height; }
        gl.viewport(0,0,width,height); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.useProgram(this.program);
        const norm = v => { const length=Math.hypot(...v); return v.map(x=>x/length); };
        const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
        const az=scene.base_azimuth+camera.azimuth*Math.PI/180, el=camera.elevation*Math.PI/180;
        const view=[Math.sin(az)*Math.cos(el),Math.sin(el),Math.cos(az)*Math.cos(el)];
        const forward=view.map(x=>-x), right=norm(cross(forward,[0,1,0])), down=cross(right,forward).map(x=>-x);
        const center=scene.follow ? [...scene.centers[frame]] : [...scene.center]; center[1]=scene.center[1];
        const extent=scene.extent, halfFov=35*Math.PI/360;
        const distance=extent/2/Math.tan(halfFov)*1.1/camera.zoom;
        const target=center.map((x,i)=>x+extent*(camera.pan_x*right[i]-camera.pan_y*down[i]));
        const eye=target.map((x,i)=>x+distance*view[i]);
        for (const [name,value] of Object.entries({eye,right,down,forward,light:norm([view[0],view[1]+0.6,view[2]])})) gl.uniform3fv(this.uniform[name],value);
        const focal=0.5*Math.min(width,height)/Math.tan(halfFov);
        gl.uniform2f(this.uniform.focal,2*focal/width,2*focal/height);
        const bindPosition = buffer => {
            gl.bindBuffer(gl.ARRAY_BUFFER,buffer); gl.enableVertexAttribArray(this.position);
            gl.vertexAttribPointer(this.position,3,gl.FLOAT,false,0,0);
        };
        if(scene.floor) {
            const floor=[], n=Math.ceil(extent/0.5), y=scene.floor_y;
            for(let i=-n;i<=n;i++) {
                const d=i*0.5, r=n*0.5;
                floor.push(target[0]+d,y,target[2]-r,target[0]+d,y,target[2]+r);
                floor.push(target[0]-r,y,target[2]+d,target[0]+r,y,target[2]+d);
            }
            bindPosition(this.floorBuffer); gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(floor),gl.DYNAMIC_DRAW);
            gl.uniform1i(this.uniform.floorPass,1); gl.drawArrays(gl.LINES,0,floor.length/3);
        }
        bindPosition(this.vertexBuffer);
        if(frame!==this.frame) {
            const start=frame*scene.vertex_count*3;
            gl.bufferSubData(gl.ARRAY_BUFFER,0,this.vertices.subarray(start,start+scene.vertex_count*3)); this.frame=frame;
        }
        gl.uniform1i(this.uniform.floorPass,0);
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,this.indexBuffer);
        gl.drawElements(gl.TRIANGLES,scene.index_count,gl.UNSIGNED_INT,0);
    }
    dispose() {
        const gl=this.gl;
        for(const buffer of [this.vertexBuffer,this.indexBuffer,this.floorBuffer]) gl.deleteBuffer(buffer);
        gl.deleteProgram(this.program);
        this.vertices=null; this.indices=null;
    }
}
