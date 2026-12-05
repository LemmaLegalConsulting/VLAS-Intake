import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react-swc';
import { viteSingleFile } from "vite-plugin-singlefile";

export default defineConfig({
    base: "./", //Use relative paths so it works at any mount path
    plugins: [react(), viteSingleFile()],
    server: {
        proxy: {
            '/ws': {
                target: 'ws://127.0.0.1:8765',
                ws: true,
            },
        },
    },
});
