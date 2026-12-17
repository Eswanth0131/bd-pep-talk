export default {
  // Allow dev assets and hot reload from the local development hosts.
  allowedDevOrigins: ["localhost", "127.0.0.1", "0.0.0.0"],
  async rewrites() {
    return [{
      source: "/api/:path*",
      destination: (process.env.PEP_TALK_API || "http://127.0.0.1:8000") + "/:path*",
    }];
  },
};
