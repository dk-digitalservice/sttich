{
  description = "sttich: local speech-to-text server, meeting transcription and a Wayland dictation client";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      packages = forAllSystems (pkgs:
        let p = import ./nix/packages.nix { inherit pkgs; };
        in p // { default = p.sttich; });

      # services.sttich-server: the server as a system service (GPU or CPU).
      nixosModules.default = import ./nix/nixos-module.nix self;

      # services.sttich-server (local, on demand) and programs.sttich-dictate.
      homeManagerModules.default = import ./nix/home-module.nix self;

      devShells = forAllSystems (pkgs: {
        default = pkgs.mkShell {
          packages = [ pkgs.uv pkgs.python311 pkgs.ffmpeg-headless ];
          # The manylinux wheels (sherpa-onnx, numpy, …) need these at runtime.
          LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [ pkgs.stdenv.cc.cc.lib pkgs.zlib ];
          UV_PYTHON = "${pkgs.python311}/bin/python3.11";
          UV_PYTHON_DOWNLOADS = "never";
        };
      });

      checks = forAllSystems (pkgs:
        let
          system = pkgs.stdenv.hostPlatform.system;
          eval = nixpkgs.lib.nixosSystem {
            inherit system;
            modules = [
              self.nixosModules.default
              {
                boot.isContainer = true;
                system.stateVersion = "25.11";
                services.sttich-server = {
                  enable = true;
                  glossary.enable = true;
                  candidates.enable = true;
                };
              }
            ];
          };
        in
        self.packages.${system} // {
          # Evaluates the NixOS module and builds the resulting unit file.
          nixos-module = eval.config.systemd.units."sttich-server.service".unit;
        });
    };
}
